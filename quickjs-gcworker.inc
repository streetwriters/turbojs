/* A second thread that looks for garbage in cycles (QJS_GC_WORKER=1), in memory that the JS thread goes on to use. In a reconcile the JS thread names the cohorts that
   are due and goes on. The worker copies each of their objects, does the trial deletion with what it copied, and keeps a fingerprint of the copy of each one that seems
   dead. Nothing that it reads has to be right: an object can change while it is read, or be another one by then.

   In a later reconcile, where all counts are exact, the JS thread compares the fingerprints with what is there now. When an object is what the worker has read, its
   count and all that it holds are, too. So when all of a group are, their counts are made up of each other's references now, and they are garbage. What differs lives, and
   so does all that it holds. Then they are freed, by lists that the worker has made ready.

   The worker follows no pointer but to cells and to memory that the map of the regions has, and none of that is given back to the system while it works. What it cannot
   read, or what only its class knows, counts as held from outside. */

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#define GCW_REG_SHIFT 21
#define GCW_CELL_MAX 1024
#define GCW_BLIND 15
#define GCW_TSHIFT 4        /* of JS_PROP_TMASK */
_Static_assert(JS_REGION_SIZE == 1 << GCW_REG_SHIFT, "the size of a region");
_Static_assert(!QJS_FIELD4 && !QJS_HEAD8, "the layout that is read here");

typedef uint64_t __attribute__((may_alias)) GCWWord;     /* of memory that has anything */
/* A shape, or the bytecode of functions, that members have */
typedef struct GCWThing {
    void *p;
    uint64_t print;
    uint32_t dead;              /* so many of the dead members have it */
    uint32_t n, at;             /* of a shape: its properties, and where an object has them */
    uint32_t kinds;             /* and where w->kind has their flags, UINT32_MAX: each is a value */
    uint16_t class_id;
    bool code, bad;
} GCWThing;
typedef struct GCWPart { void *p; uint64_t print; uint32_t bytes, member; } GCWPart;     /* memory beside that of the object */
typedef struct GCWChunk { uint32_t box, from, n, stride, bits; } GCWChunk;      /* a chunk, and which of the dead are in it */

typedef struct JSGCWorker {
    JSRuntime *rt;
    js_thread_t thread;
    js_mutex_t lock;
    js_cond_t cond;
    int state;                  /* GCW_IDLE ..., written by one of both at a time */
    bool quit, dropped;         /* dropped: all was collected meanwhile */
    uint32_t blind, unread;     /* so many looks are left to the JS thread, for the last one of the worker found little and could not read all */
    bool failed;
    int age;
    GCOCohort *given;           /* what to look at. GCOCohort.at is the age */
    uint64_t t_ask, t_check, t_free, runs, seen, found, nots, lost, changed, helped, worker_t, longest;  /* statistics */
    uintptr_t *map; uint32_t map_cap;   /* the regions that can be read */
    GCNotes next;               /* what lives and is looked at again */
    /* as in JSRuntime.gco */
    GCOMember *member; GCOPlace *place; GCOBox *at; uint32_t *box, *edge, *stk; uint64_t *bits, *again, *gone; JSValue *out;
    uint64_t *print; uint32_t *shape, *code;    /* of each member */
    GCWThing *thing; uint32_t *slot; uint8_t *kind;
    GCWPart *part; GCWChunk *chunk; JSProperty *init; GCWWord *tmp;
    uint32_t n, dead, box_n, place_n, edge_n, out_n, bits_n, thing_n, kind_n, part_n, chunk_n, init_n;
    uint32_t member_cap, place_cap, at_cap, box_cap, edge_cap, stk_cap, bits_cap, again_cap, gone_cap, out_cap, print_cap, shape_cap, code_cap, thing_cap, slot_cap, kind_cap, part_cap,
        chunk_cap, init_cap, tmp_cap;
} JSGCWorker;
enum { GCW_IDLE, GCW_ASKED, GCW_DONE };

/* Also called by the worker: gcw_begin has seen that the functions for memory can be */
static bool gcw_table(JSRuntime *rt, void *t, uint32_t *cap, size_t need, size_t size)
{
    size_t n = *cap ? *cap : 4096;
    void *p;

    if (likely(need <= *cap))
        return true;
    while (n < need)
        n *= 2;
    if (n > UINT32_MAX / 2 || (p = js_table_realloc(rt, *(void **)t, n * size)) == NULL)
        return false;
    *(void **)t = p;
    *cap = (uint32_t)n;
    return true;
}
#define GCW_TABLE(w, f, need) gcw_table((w)->rt, &(w)->f, &(w)->f##_cap, (need), sizeof(*(w)->f))

/* ---- fingerprints ---- */

static uint64_t gcw_key[GCW_CELL_MAX / 8];
static void gcw_keys(void)
{
    uint64_t x = (uint64_t)js__hrtime_ns() ^ (uintptr_t)&x;
    unsigned i;

    for (i = 0; i < countof(gcw_key); i++) {
        uint64_t z = x += 0x9e3779b97f4a7c15ull;

        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ z >> 27) * 0x94d049bb133111ebull;
        gcw_key[i] = z ^ z >> 31;
    }
}
/* Of a multiple of 8 bytes, GCW_CELL_MAX at most: the sum of the products of the halves of each word, each with a key of its place (NH). That two that differ have the same
   is as likely as 1 in 2^32, whatever the difference is. With a copy of what was read, unless `to` is NULL. */
static inline __attribute__((always_inline)) uint64_t gcw_print_to(GCWWord *to, const void *from, uint32_t bytes)
{
    const GCWWord *p = from;
    const uint32_t n = bytes / 8;
    uint64_t s = 0;
    uint32_t i = 0;

#if defined(__ARM_NEON) && defined(__aarch64__)
    uint64x2_t a = vdupq_n_u64(0), b = a;

    for (; i + 4 <= n; i += 4) {
        const uint64x2_t x = vld1q_u64((const uint64_t *)(const void *)(p + i)), y = vld1q_u64((const uint64_t *)(const void *)(p + i + 2));
        const uint32x4_t u = vaddq_u32(vreinterpretq_u32_u64(x), vreinterpretq_u32_u64(vld1q_u64(gcw_key + i))),
            v = vaddq_u32(vreinterpretq_u32_u64(y), vreinterpretq_u32_u64(vld1q_u64(gcw_key + i + 2)));
        const uint32x4_t lo = vuzp1q_u32(u, v), hi = vuzp2q_u32(u, v);

        if (to != NULL) {
            vst1q_u64((uint64_t *)(void *)(to + i), x);
            vst1q_u64((uint64_t *)(void *)(to + i + 2), y);
        }
        a = vmlal_u32(a, vget_low_u32(lo), vget_low_u32(hi));
        b = vmlal_high_u32(b, lo, hi);
    }
    s = vaddvq_u64(vaddq_u64(a, b));
#endif
    for (; i < n; i++) {
        const uint64_t w = __atomic_load_n(p + i, __ATOMIC_RELAXED);

        if (to != NULL)
            to[i] = w;
        s += (uint64_t)((uint32_t)w + (uint32_t)gcw_key[i]) * (uint32_t)((uint32_t)(w >> 32) + (uint32_t)(gcw_key[i] >> 32));
    }
    return s;
}
static inline uint64_t gcw_print(const GCWWord *p, uint32_t bytes) { return gcw_print_to(NULL, p, bytes); }
static uint64_t gcw_print_long(const GCWWord *p, uint32_t bytes)
{
    uint64_t h = bytes;

    while (bytes != 0) {
        const uint32_t n = bytes < GCW_CELL_MAX ? bytes : GCW_CELL_MAX;
        const __uint128_t s = (__uint128_t)(h ^ gcw_print(p, n)) * 0x9e3779b97f4a7c15ull;

        h = (uint64_t)s ^ (uint64_t)(s >> 64);
        p += n / 8;
        bytes -= n;
    }
    return h;
}
/* Each word is read once */
static inline __attribute__((always_inline)) void gcw_copy(GCWWord *to, const void *from, uint32_t bytes)
{
    uint32_t i;

    for (i = 0; i < bytes / 8; i++)
        to[i] = __atomic_load_n((const GCWWord *)from + i, __ATOMIC_RELAXED);
}
/* What the shape says of its objects. `kind`: room for the flags of n properties, or NULL. */
static uint64_t gcw_shape_print(const JSShape *sh, uint32_t n, uint32_t at, uint8_t *kind, bool *plain)
{
    const JSShapeProperty *pr = get_shape_prop((JSShape *)(uintptr_t)sh);
    uint64_t h = (uint64_t)n << 32 | at;
    uint32_t i;
    unsigned all = 0;

    for (i = 0; i < n; i++) {
        uint32_t word;
        unsigned k;

        word = __atomic_load_n((const uint32_t *)(const void *)&pr[i], __ATOMIC_RELAXED);
        k = ((const JSShapeProperty *)(const void *)&word)->flags & JS_PROP_TMASK;
        all |= k;
        if (kind != NULL)
            kind[i] = (uint8_t)(k >> GCW_TSHIFT);
        if (k != 0)
            h = (h ^ ((uint64_t)i << 8 | k)) * 0x9e3779b97f4a7c15ull, h ^= h >> 29;
    }
    if (plain != NULL)
        *plain = all == 0;
    return h;
}

/* ---- the worker ---- */

static inline uint32_t gcw_hash(uintptr_t key, uint32_t cap) { return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 40) & (cap - 1); }
/* Whether there is memory */
static inline bool gcw_can(const JSGCWorker *w, const void *p, size_t bytes)
{
    const uintptr_t a = (uintptr_t)p, key = a >> GCW_REG_SHIFT;
    uint32_t i;

    if ((a & 7) != 0)
        return false;
    if (Y_REG(p))
        return (a & 0xffff) + bytes <= 65536;
#if QJS_SHAPE32
    if (a >= (uintptr_t)js_shape_mem.base && a < (uintptr_t)js_shape_mem.end)
        return bytes <= (uintptr_t)js_shape_mem.end - a;
#endif
    if ((a & (JS_REGION_SIZE - 1)) + bytes > JS_REGION_SIZE)
        return false;
    for (i = gcw_hash(key, w->map_cap); w->map[i] != 0; i = (i + 1) & (w->map_cap - 1))
        if (w->map[i] == key)
            return true;
    return false;
}
static inline uint32_t gcw_place(const JSGCWorker *w, const void *p)
{
    const GCOBox *x;
    uint32_t i;

    if (!Y_REG(p))
        return 0;
    x = &w->at[((uintptr_t)p - (uintptr_t)Y_BASE) >> 16];
    if (x->first == 0)
        return 0;
    i = (uint32_t)(((uint64_t)((uint32_t)((uintptr_t)p & 0xffff) - 8 - 64) * x->inv) >> 32);
    return i < x->n ? x->first + i : 0;
}
static inline uint8_t *gcw_chunk(uint32_t box) { return (uint8_t *)(uintptr_t)Y_BASE + ((uintptr_t)box << 16); }
static inline void *gcw_object(const JSGCWorker *w, const GCOMember *m)
{
    const uint32_t b = gco_box(m->r);

    return gcw_chunk(b) + 64 + 8 + (size_t)gco_in_box(m->r) * w->at[b].stride;
}
static inline void gcw_value(JSGCWorker *w, JSValue v)
{
    if (!JS_VALUE_HAS_REF_COUNT(v))
        return;
    if (JS_VALUE_GET_TAG(v) == JS_TAG_OBJECT) {
        const uint32_t at = gcw_place(w, JS_VALUE_GET_PTR(v));

        if (at != 0 && w->place[at].member != 0) {
            w->place[at].left--;
            if (unlikely(w->edge_n == w->edge_cap) && !GCW_TABLE(w, edge, (size_t)w->edge_n + 1)) {
                w->failed = true;
                return;
            }
            w->edge[w->edge_n++] = at;
            return;
        }
    }
    if (unlikely(w->out_n == w->out_cap) && !GCW_TABLE(w, out, (size_t)w->out_n + 1)) {
        w->failed = true;
        return;
    }
    w->out[w->out_n++] = v;
}
/* The number of a shape or a bytecode, 0: it cannot be read */
static uint32_t gcw_thing(JSGCWorker *w, void *p, bool code)
{
    uint32_t i, k;
    GCWThing *t;

    for (i = gcw_hash((uintptr_t)p >> 4, w->slot_cap); (k = w->slot[i]) != 0; i = (i + 1) & (w->slot_cap - 1))
        if (w->thing[k].p == p)
            return w->thing[k].code == code ? k : 0;
    if (!gcw_can(w, p, code ? sizeof(JSFunctionBytecode) : sizeof(JSShape)) || !GCW_TABLE(w, thing, (size_t)w->thing_n + 1))
        return 0;
    t = &w->thing[w->thing_n];
    *t = (GCWThing){ .p = p, .code = code };
    if (code) {
        t->print = t->n = __atomic_load_n(&((JSFunctionBytecode *)p)->closure_var_count, __ATOMIC_RELAXED);
    } else {
        JSShape *sh = p;
        bool plain;

        t->n = (uint32_t)__atomic_load_n(&sh->prop_count, __ATOMIC_RELAXED);
        t->at = __atomic_load_n(&sh->props_at, __ATOMIC_RELAXED);
        t->class_id = __atomic_load_n(&sh->class_id, __ATOMIC_RELAXED);
        if (t->n > GCO_BIG || !gcw_can(w, p, sizeof(JSShape) + (size_t)t->n * sizeof(JSShapeProperty)) || !GCW_TABLE(w, kind, (size_t)w->kind_n + t->n))
            return 0;
        t->print = gcw_shape_print(sh, t->n, t->at, w->kind + w->kind_n, &plain);
        t->kinds = plain ? UINT32_MAX : w->kind_n;
        w->kind_n += plain ? 0 : t->n;
    }
    w->slot[i] = w->thing_n++;
    if (w->thing_n * 2 > w->slot_cap) {
        uint32_t *s = js_table_calloc(w->rt, (size_t)w->slot_cap * 2, sizeof(*s));

        if (s == NULL) {
            w->failed = true;
            return 0;
        }
        js_table_free(w->rt, w->slot);
        w->slot = s;
        w->slot_cap *= 2;
        for (k = 1; k < w->thing_n; k++) {
            for (i = gcw_hash((uintptr_t)w->thing[k].p >> 4, w->slot_cap); s[i] != 0; i = (i + 1) & (w->slot_cap - 1))
                ;
            s[i] = k;
        }
    }
    return w->thing_n - 1;
}
/* A copy of what the object has in memory of its own, `bytes` 0: nothing of it matters. NULL: it cannot be read. */
static const void *gcw_part(JSGCWorker *w, void *p, size_t bytes, uint32_t i, uint32_t room)
{
    if (!gcw_can(w, p, bytes) || bytes > GCO_BIG * sizeof(JSProperty) || !GCW_TABLE(w, part, (size_t)w->part_n + 1) || !GCW_TABLE(w, tmp, (size_t)(room + 1) * GCO_BIG * 2))
        return NULL;
    GCWWord *to = w->tmp + (size_t)room * GCO_BIG * 2;
    gcw_copy(to, p, (uint32_t)bytes);
    w->part[w->part_n++] = (GCWPart){ p, bytes != 0 ? gcw_print_long(to, (uint32_t)bytes) : 0, (uint32_t)bytes, i };
    return to;
}
/* Notes what the member holds, `o` the copy and `p` the address of it. False: it counts as held from outside. */
static bool gcw_visit(JSGCWorker *w, const JSObject *o, JSObject *p, uint32_t stride, uint32_t k)
{
    const uint8_t *const end = (const uint8_t *)o - 8 + stride;
    const GCWThing *t;
    const JSProperty *v;
    const JSValue *e = NULL;
    JSVarRef *const *vr = NULL;
    const uint32_t edge_n = w->edge_n, out_n = w->out_n, part_n = w->part_n, init_n = w->init_n;
    uint32_t i, n, held = 0, class_id;

    w->shape[k] = w->code[k] = 0;
    if (JS_RC(o) <= 0 || JS_GC_IN_ZCT(o) || JS_GC_ENROLLED(o) || JS_GC_MARK(o) || Y_KIND(o) == 0x80 || !Y_IS_CELL(js_rc(o)->u.block_idx))
        return false;
    if (JS_GC_TYPE(o) == JS_GC_OBJ_TYPE_VAR_REF) {
        if (!((const JSVarRef *)(const void *)o)->is_detached)
            return false;
        gcw_value(w, ((const JSVarRef *)(const void *)o)->value);
        return true;
    }
    if (JS_GC_TYPE(o) != JS_GC_OBJ_TYPE_JS_OBJECT || JO_T(o)->has_weak_ref || JO_T(o)->free_mark || JS_RC_STAYS(o) || (w->shape[k] = gcw_thing(w, JS_SHAPE(o), false)) == 0)
        return false;
    class_id = QJS_SMALL_HEAD ? w->thing[w->shape[k]].class_id : JS_CLASS(o);
    if (class_id != JS_CLASS_OBJECT && class_id != JS_CLASS_ARRAY && class_id != JS_CLASS_BYTECODE_FUNCTION)
        return false;
    if (class_id == JS_CLASS_BYTECODE_FUNCTION && (w->code[k] = gcw_thing(w, o->u.func.function_bytecode, true)) == 0)
        return false;
    t = &w->thing[w->shape[k]];
    n = t->n;
    v = (const JSProperty *)(const void *)((const uint8_t *)o + (t->at & ~1u));
    if (unlikely(t->at & 1)) {
        if ((const uint8_t *)v + sizeof(void *) > end || (v = gcw_part(w, *(void *const *)(const void *)v, n * sizeof(*v), k, 0)) == NULL)
            goto no;
    } else if ((const uint8_t *)(v + n) > end) {
        goto no;
    }
    if (class_id == JS_CLASS_ARRAY) {
        e = JS_ARR_REFS_RD(o);
        held = e != NULL ? js_array_held(o) : 0;
        if (held > GCO_BIG)
            goto no;
        if (JS_VALUES_INSIDE(o)) {
            const size_t at = (uintptr_t)e - (uintptr_t)p;

            if (e != NULL && at + held * sizeof(*e) > stride - 8)
                goto no;
            e = e != NULL ? (const JSValue *)(const void *)((const uint8_t *)o + at) : NULL;
        } else if (JS_ARR_RAW(o) != NULL && (e = gcw_part(w, JS_ARR_RAW(o), held * sizeof(*e), k, 1)) == NULL) {
            goto no;
        }
    } else if (class_id == JS_CLASS_BYTECODE_FUNCTION && (vr = o->u.func.var_refs) != NULL) {
        held = w->thing[w->code[k]].n;
        if (JS_REFS_INSIDE(o)) {
            const size_t at = (uintptr_t)vr - (uintptr_t)p;

            if (at + held * sizeof(*vr) > stride - 8)
                goto no;
            vr = (JSVarRef *const *)(const void *)((const uint8_t *)o + at);
        } else if (held > GCO_BIG || (vr = gcw_part(w, o->u.func.var_refs, held * sizeof(*vr), k, 1)) == NULL) {
            goto no;
        }
    }
    if (likely(t->kinds == UINT32_MAX)) {
        for (i = 0; i < n; i++)
            gcw_value(w, v[i].u.value);
    } else {
        const uint8_t *kind = w->kind + t->kinds;

        for (i = 0; i < n; i++) {
            if (kind[i] == 0) {
                gcw_value(w, v[i].u.value);
            } else if (kind[i] == JS_PROP_AUTOINIT >> GCW_TSHIFT && gco_plain_init((JSProperty *)(uintptr_t)&v[i]) && GCW_TABLE(w, init, (size_t)w->init_n + 1)) {
                w->init[w->init_n++] = v[i];
            } else {
                goto no;
            }
        }
    }
    for (i = 0; e != NULL && i < held; i++)
        gcw_value(w, e[i]);
    if (class_id == JS_CLASS_BYTECODE_FUNCTION) {
        if (o->u.func.home_object != NULL)
            gcw_value(w, JS_MKPTR(JS_TAG_OBJECT, o->u.func.home_object));
        for (i = 0; vr != NULL && i < held; i++)
            if (vr[i] != NULL)
                gcw_value(w, JS_MKPTR(JS_TAG_OBJECT, vr[i]));
    }
    return true;
no:
    while (w->edge_n > edge_n)
        w->place[w->edge[--w->edge_n]].left++;
    w->out_n = out_n;
    w->part_n = part_n;
    w->init_n = init_n;
    return false;
}
/* The numbers become members, in the order of their addresses. */
static bool gcw_enter(JSGCWorker *w)
{
    const GCOCohort *c;
    uint32_t i, k, n = 0;
    size_t all = 1;

    for (c = w->given; c != NULL; c = c->next)
        all += c->t.n;
    if (!GCW_TABLE(w, member, all) || !GCW_TABLE(w, stk, all) || !GCW_TABLE(w, print, all) || !GCW_TABLE(w, shape, all) || !GCW_TABLE(w, code, all) ||
        !GCW_TABLE(w, place, 1) || !GCW_TABLE(w, thing, 1) || w->slot == NULL)
        return false;
    w->place[0] = (GCOPlace){ 0 };
    w->place_n = w->thing_n = 1;
    for (c = w->given; c != NULL; c = c->next) {
        for (i = 0; i < c->t.n; i++) {
            const uint32_t r = c->t.v[i], b = gco_box(r), at = gco_in_box(r);
            GCOBox *x;

            if (!(r & GCR_CELL))
                continue;               /* found with the whole heap */
            x = &w->at[b];
            if (x->first == 0) {
                const YSide *sd = Y_SIDE_OF(gcw_chunk(b));
                const uint32_t stride = __atomic_load_n(&sd->stride, __ATOMIC_RELAXED), cells = stride >= Y_CELL_MIN && stride <= GCW_CELL_MAX && stride % 8 == 0 ? (65536 - 64) / stride : 0,
                    words = (cells + 63) / 64;

                if (!GCW_TABLE(w, box, (size_t)w->box_n + 1))
                    return false;
                w->box[w->box_n++] = b;
                x->first = w->place_n;
                x->n = cells;
                x->bits = w->bits_n;
                x->stride = stride;
                x->inv = cells != 0 ? UINT32_MAX / stride + 1 : 0;
                if (!GCW_TABLE(w, place, (size_t)w->place_n + cells + 1) || !GCW_TABLE(w, bits, (size_t)w->bits_n + words) || !GCW_TABLE(w, again, (size_t)w->bits_n + words) ||
                    !GCW_TABLE(w, gone, (size_t)w->bits_n + words))
                    return false;
                memset(w->place + w->place_n, 0, (cells + 1) * sizeof(*w->place));
                memset(w->bits + w->bits_n, 0, words * sizeof(*w->bits));
                memset(w->again + w->bits_n, 0, words * sizeof(*w->again));
                memset(w->gone + w->bits_n, 0, words * sizeof(*w->gone));
                w->place_n += cells + 1;
                w->bits_n += words;
            }
            if (at >= x->n || !(__atomic_load_n(&Y_OCC_OF(gcw_chunk(b))[at / 64], __ATOMIC_RELAXED) >> at % 64 & 1))
                continue;
            w->bits[x->bits + at / 64] |= 1ull << at % 64;
            if (c->at + 1 < GCO_AGES)
                w->again[x->bits + at / 64] |= 1ull << at % 64;
        }
    }
    for (i = 0; i < w->box_n; i++) {
        const uint32_t b = w->box[i];
        const GCOBox *x = &w->at[b];

        for (k = 0; k < x->n; k += 64) {
            uint64_t m;

            for (m = w->bits[x->bits + k / 64]; m != 0; m &= m - 1) {
                const uint32_t at = k + (uint32_t)ctz64(m);

                w->member[n].r = GCR_CELL | b << GCR_CELL_BITS | at;
                w->member[n].at = x->first + at;
                w->member[n].age = !(w->again[x->bits + k / 64] >> at % 64 & 1);
                w->place[x->first + at].member = ++n;
            }
        }
    }
    w->n = n;
    return true;
}
/* What the JS thread needs of the dead is put together. */
static void gcw_ready(JSGCWorker *w)
{
    const GCOMember *m = w->member;
    const GCOPlace *at = w->place;
    const uint32_t *s = w->stk;
    uint32_t i, k, j, out = 0, part = 0, shape = 0, shapes = 0, code = 0, codes = 0;
    JSValue *let;
    GCWChunk *c = NULL;

    /* behind all others: those of the members that live are overwritten */
    if (!GCW_TABLE(w, out, (size_t)w->out_n + w->edge_n + 1)) {
        w->failed = true;
        return;
    }
    let = w->out + w->out_n;
    for (i = 0; i < w->dead; i = k) {           /* members that are dead and follow one another */
        uint32_t last, n;

        for (k = i + 1; k < w->dead && s[k] == s[k - 1] + 1; k++)
            ;
        last = s[k - 1] + 1;
        for (j = m[s[i]].from; j < m[last].from; j++)
            if (unlikely(at[w->edge[j]].left != 0))
                *let++ = JS_MKPTR(JS_TAG_OBJECT, gcw_object(w, &m[at[w->edge[j]].member - 1]));
        n = m[last].out - m[s[i]].out;
        if (out != m[s[i]].out)
            memmove(w->out + out, w->out + m[s[i]].out, n * sizeof(*w->out));
        out += n;
    }
    for (i = 0; i < w->dead; i++) {
        const uint32_t r = m[s[i]].r, b = gco_box(r), a = gco_in_box(r);

        if (c == NULL || c->box != b) {
            if (c != NULL)
                c->n = i - c->from;
            if (!GCW_TABLE(w, chunk, (size_t)w->chunk_n + 1)) {
                w->failed = true;
                return;
            }
            c = &w->chunk[w->chunk_n++];
            *c = (GCWChunk){ b, i, 0, w->at[b].stride, w->at[b].bits };
        }
        w->gone[c->bits + a / 64] |= 1ull << a % 64;
        if (w->shape[s[i]] != shape) {
            w->thing[shape].dead += shapes;
            shape = w->shape[s[i]];
            shapes = 0;
        }
        shapes++;
        if (w->code[s[i]] != code) {
            w->thing[code].dead += codes;
            code = w->code[s[i]];
            codes = 0;
        }
        codes++;
    }
    if (c != NULL)
        c->n = i - c->from;
    w->thing[shape].dead += shapes;
    w->thing[code].dead += codes;
    j = (uint32_t)(let - (w->out + w->out_n));
    memmove(w->out + out, w->out + w->out_n, j * sizeof(*w->out));
    w->out_n = out + j;
    for (i = 0; i < w->part_n; i++)
        if (at[m[w->part[i].member].at].left == 0)
            w->part[part++] = w->part[i];
    w->part_n = part;
}
static void gcw_search(JSGCWorker *w)
{
    GCWWord buf[GCW_CELL_MAX / 8];
    GCOMember *m;
    GCOPlace *at;
    uint32_t i, k, sp = 0, *s;

    w->unread = w->box_n = w->edge_n = w->out_n = w->bits_n = w->dead = w->n = w->kind_n = w->part_n = w->chunk_n = w->init_n = w->next.n = 0;
    w->failed = !gcw_enter(w);
    if (w->failed)
        return;
    m = w->member;
    at = w->place;
    s = w->stk;
    for (i = 0; i < w->n; i++) {
        const uint32_t stride = w->at[gco_box(m[i].r)].stride;
        JSObject *p = gcw_object(w, &m[i]);
        GCOPlace *q = &at[m[i].at];

        if (i + GCO_FAR < w->n) {
            const uint8_t *a = gcw_object(w, &m[i + GCO_FAR]);

            __builtin_prefetch(a - 8, 0, 3);
            __builtin_prefetch(a + 56, 0, 3);
        }
        m[i].from = w->edge_n;
        m[i].out = w->out_n;
        w->print[i] = gcw_print_to(buf, (const uint8_t *)p - 8, stride);
        m[i].how = gcw_visit(w, (const JSObject *)(const void *)&buf[1], p, stride, i) ? GCO_READ : GCO_NOT;
        if (m[i].how == GCO_NOT) {
            q->left = INT32_MAX / 2;
            w->unread++;
        } else {
            q->left += js_gc_rc((const JSGCObjectHeader *)(const void *)&buf[1]);
        }
    }
    m[w->n].from = w->edge_n;
    m[w->n].out = w->out_n;
    w->failed |= w->edge_n >> 28 != 0;
    if (w->failed)
        return;
    for (i = 0; i < w->n; i++) {
        s[sp] = i;
        sp += at[m[i].at].left != 0;
    }
    while (sp != 0) {
        i = s[--sp];
        for (k = m[i].from; k < m[i + 1].from; k++) {
            GCOPlace *q = &at[w->edge[k]];

            if (q->left == 0) {
                q->left = 1;
                s[sp++] = q->member - 1;
            }
        }
    }
    for (i = k = 0; i < w->n; i++) {
        const bool lives = at[m[i].at].left != 0;
        const bool init = m[i].how == GCO_READ && w->shape[i] != 0 && w->thing[w->shape[i]].kinds != UINT32_MAX;

        if (init) {                     /* one for each property of this kind */
            const GCWThing *t = &w->thing[w->shape[i]];
            uint32_t j;

            for (j = 0; j < t->n; j++)
                if (w->kind[t->kinds + j] != 0) {
                    if (!lives)
                        w->init[sp++] = w->init[k];
                    k++;
                }
        }
        if (!lives)
            s[w->dead++] = i;
        else if (m[i].age == 0)
            gcr_add(w->rt, &w->next, m[i].r);
    }
    w->init_n = sp;
    gcw_ready(w);
}
static void *gcw_main(void *opaque)
{
    JSGCWorker *w = opaque;

    js_mutex_lock(&w->lock);
    for (;;) {
        uint64_t t;

        while (!w->quit && __atomic_load_n(&w->state, __ATOMIC_RELAXED) != GCW_ASKED)
            js_cond_wait(&w->cond, &w->lock);
        if (w->quit)
            break;
        js_mutex_unlock(&w->lock);
        t = js_cycles();
        gcw_search(w);
        w->worker_t += js_cycles() - t;
        __atomic_store_n(&w->state, GCW_DONE, __ATOMIC_RELEASE);
        js_mutex_lock(&w->lock);
    }
    js_mutex_unlock(&w->lock);
    return NULL;
}

/* ---- the JS thread ---- */

static bool gcw_map(JSGCWorker *w)
{
    uint32_t i, k, cap;

    gcw_regions_enter();
    for (cap = 64; cap < gcw_regions.n * 2; cap *= 2)
        ;
    if (cap > w->map_cap) {
        js_table_free(w->rt, w->map);
        w->map = js_table_calloc(w->rt, cap, sizeof(*w->map));
        w->map_cap = w->map != NULL ? cap : 0;
    } else {
        memset(w->map, 0, w->map_cap * sizeof(*w->map));
    }
    for (i = 0; i < gcw_regions.n && w->map_cap != 0; i++) {
        const uintptr_t key = gcw_regions.v[i] >> GCW_REG_SHIFT;

        for (k = gcw_hash(key, w->map_cap); w->map[k] != 0; k = (k + 1) & (w->map_cap - 1))
            ;
        w->map[k] = key;
    }
    if (w->map_cap != 0)
        gcw_regions.busy++;
    gcw_regions_leave();
    return w->map_cap != 0;
}
static void gcw_longest(JSGCWorker *w, uint64_t t) { if (t > w->longest) w->longest = t; }
/* The cohorts up to this age are looked at by the worker from now on. */
static void gcw_ask(JSRuntime *rt, int age)
{
    JSGCWorker *w = rt->gco.worker;
    uint64_t t = js_cycles();
    int k;

    w->age = age;
    for (k = 0; k <= age; k++) {
        GCOCohort *c;

        while ((c = rt->gco.age[k].first) != NULL && (k < age || rt->gco.made - c->stamp >= gco_need(rt, age))) {
            rt->gco.age[k].first = c->next;
            if (c->next == NULL)
                rt->gco.age[k].last = NULL;
            c->at = k;
            c->next = w->given;
            w->given = c;
        }
    }
    w->dropped = false;
    if (!gcw_map(w)) {
        gcr_lost(rt);
        return;
    }
    js_mutex_lock(&w->lock);
    __atomic_store_n(&w->state, GCW_ASKED, __ATOMIC_RELEASE);
    js_cond_signal(&w->cond);
    js_mutex_unlock(&w->lock);
    w->runs++;
    t = js_cycles() - t;
    w->t_ask += t;
    gcw_longest(w, t);
}
#define GCW_SWAP(f) do { __typeof__(rt->gco.f) f_ = rt->gco.f; rt->gco.f = w->f; w->f = f_; } while (0)
static void gcw_swap(JSRuntime *rt, JSGCWorker *w)
{
    GCW_SWAP(member); GCW_SWAP(place); GCW_SWAP(at); GCW_SWAP(edge); GCW_SWAP(stk);
}
static inline bool gcw_thing_same(GCWThing *t)
{
    if (t->code)
        return ((JSFunctionBytecode *)t->p)->closure_var_count == (int)t->n;
    return ((JSShape *)t->p)->prop_count == (int)t->n && ((JSShape *)t->p)->props_at == t->at && ((JSShape *)t->p)->class_id == t->class_id && gcw_shape_print(t->p, t->n, t->at, NULL, NULL) == t->print;
}
/* Whether all that seemed dead is what the worker has read; what is not is noted as alive. */
static no_inline bool gcw_check(JSGCWorker *w)
{
    const GCOMember *m = w->member;
    const uint32_t *s = w->stk;
    uint32_t i, k, bad = 0;

    for (i = 0; i < w->chunk_n; i++) {
        const GCWChunk *c = &w->chunk[i];
        const uint8_t *first = gcw_chunk(c->box) + 64;
        const uint64_t *occ = Y_OCC_OF(first);
        const uint32_t stride = c->stride;
        const bool same = Y_SIDE_OF(first)->stride == stride;

        for (k = c->from; k < c->from + c->n; k++) {
            const uint32_t at = gco_in_box(m[s[k]].r);

            if (likely(k + 10 < w->dead)) {
                const uint8_t *a = first + (size_t)gco_in_box(m[s[k + 10]].r) * stride;

                __builtin_prefetch(a, 0, 3);
                __builtin_prefetch(a + 64, 0, 3);
            }
            if (unlikely(!same || !(occ[at / 64] >> at % 64 & 1) || gcw_print((const GCWWord *)(const void *)(first + (size_t)at * stride), stride) != w->print[s[k]])) {
                w->place[m[s[k]].at].left = 1;
                bad++;
            }
        }
    }
    /* only what an object holds that is still the same can be looked at */
    if (bad == 0) {
        for (i = 1; i < w->thing_n; i++)
            if (w->thing[i].dead != 0 && !gcw_thing_same(&w->thing[i]))
                w->thing[i].bad = true, bad++;
    } else {
        for (i = 0; i < w->dead; i++) {
            const uint32_t d = s[i], sh = w->shape[d], b = w->code[d];

            if (w->place[m[d].at].left == 0 && ((sh != 0 && !gcw_thing_same(&w->thing[sh])) || (b != 0 && !gcw_thing_same(&w->thing[b]))))
                w->place[m[d].at].left = 1;
        }
    }
    for (i = 0; i < w->part_n; i++) {
        GCOPlace *q = &w->place[m[w->part[i].member].at];

        if (i + 4 < w->part_n)
            __builtin_prefetch(w->part[i + 4].p, 0, 3);
        if (w->part[i].bytes != 0 && q->left == 0 && gcw_print_long(w->part[i].p, w->part[i].bytes) != w->part[i].print) {
            q->left = 1;
            bad++;
        }
    }
    w->changed += bad;
    return bad == 0;
}
/* Some lives after all: what it held does, too, and the rest is freed one by one. */
static no_inline void gcw_free_some(JSRuntime *rt, JSGCWorker *w)
{
    const GCOMember *m = w->member;
    uint32_t i, k, n = 0, sp = 0, *s = w->stk, *live = w->print != NULL ? (uint32_t *)(void *)w->print : NULL;      /* not needed any more */

    for (i = 1; i < w->thing_n; i++)
        if (w->thing[i].bad)
            return;                     /* next time */
    for (i = 0; i < w->dead; i++)
        if (w->place[m[s[i]].at].left != 0)
            live[sp++] = s[i];
    while (sp != 0) {
        i = live[--sp];
        for (k = m[i].from; k < m[i + 1].from; k++) {
            GCOPlace *q = &w->place[w->edge[k]];

            if (q->left == 0) {
                q->left = 1;
                live[sp++] = q->member - 1;
            }
        }
    }
    for (i = 0; i < w->dead; i++)
        if (w->place[m[s[i]].at].left == 0)
            s[n++] = s[i];
    w->dead = n;
    if (n == 0)
        return;
    rt->gco.blocks = false;
    gcw_swap(rt, w);
    gco_dead(rt, n, 0);
    gcw_swap(rt, w);
}
static no_inline void gcw_free_all(JSRuntime *rt, JSGCWorker *w)
{
    JSFreeAcc acc = { 0 };
    uint32_t i, k;

    rt->drc_in_reconcile = 1;
    rt->gc_phase = JS_GC_PHASE_DECREF;
    for (i = 0; i < w->out_n; i++) {
        if (i + 10 < w->out_n)
            __builtin_prefetch(js_rc(JS_VALUE_GET_PTR(w->out[i + 10])), 1, 3);
        gco_let_go(rt, w->out[i]);
    }
    for (i = 0; i < w->init_n; i++)
        free_property(rt, &w->init[i], JS_PROP_AUTOINIT);
    for (i = 0; i < w->part_n; i++)
        js_free_block_acc(rt, w->part[i].p, &acc);
    for (k = 0; k < 2; k++) {           /* the bytecodes first, as with one object */
        for (i = 1; i < w->thing_n; i++) {
            const GCWThing *t = &w->thing[i];

            if (t->dead == 0 || t->code == k)
                continue;
            if (t->code) {
                JSFunctionBytecode *b = t->p;
#if QJS_JIT
                const uint32_t at = b->jit_self != NULL ? gcw_place(w, b->jit_self) : 0;

                if (at != 0 && w->place[at].member != 0 && w->place[at].left == 0)
                    b->jit_self = NULL;
#endif
                JS_REF_COUNT(b) -= (int)t->dead - 1;
                JS_FreeValueRT(rt, JS_MKPTR(JS_TAG_FUNCTION_BYTECODE, b));
            } else if ((JS_REF_COUNT((JSShape *)t->p) -= (int)t->dead) <= 0) {
                js_free_shape0(rt, t->p);
            }
        }
    }
    for (i = 0; i < w->chunk_n; i++) {
        const GCWChunk *c = &w->chunk[i];
        YChunk *y = (YChunk *)(void *)gcw_chunk(c->box);
        uint64_t *occ = Y_OCC_OF(y);

        for (k = 0; k < (w->at[c->box].n + 63) / 64; k++)
            occ[k] &= ~w->gone[c->bits + k];
        gco_cells_gone(rt, y, c->n);
    }
    rt->malloc_state.malloc_count -= acc.count;
    rt->malloc_state.malloc_size -= acc.size;
    rt->gc_phase = JS_GC_PHASE_NONE;
    if (rt->zero.n != 0)
        free_zero_refcount(rt);
    rt->drc_in_reconcile = 0;
}
static void gcw_rest(JSRuntime *rt, JSGCWorker *w)
{
    uint32_t i;

    while (w->given != NULL) {
        GCOCohort *c = w->given;

        w->given = c->next;
        gco_retire(rt, c);
    }
    for (i = 0; i < w->box_n; i++)
        w->at[w->box[i]].first = 0;
    w->box_n = 0;
    if (w->slot != NULL)
        memset(w->slot, 0, w->slot_cap * sizeof(*w->slot));
    gcw_regions_idle();
}
/* What the worker found is freed, and what lives is a cohort of the next age. */
static void gcw_take(JSRuntime *rt)
{
    JSGCWorker *w = rt->gco.worker;
    uint64_t t0 = js_cycles(), t1 = t0, t;
    GCOCohort *c;

    if (!w->dropped && !w->failed) {
        if (w->dead != 0) {
            const bool same = gcw_check(w);

            t1 = js_cycles();
            if (likely(same))
                gcw_free_all(rt, w);
            else
                gcw_free_some(rt, w);
        }
        if (w->next.n != 0 && (c = gco_new(rt)) != NULL) {
            const GCNotes v = c->t;

            c->t = w->next;
            w->next = v;
            gco_append(rt, 1, c);
        }
        w->seen += w->n;
        w->found += w->dead;
        w->blind = w->unread > w->n / 64 && w->dead < w->n / 2 ? GCW_BLIND : 0;
        w->nots += w->unread;
        gco_learn(rt, w->age, w->n, w->dead);
        gco_pace(rt, w->n, w->dead);
    } else {
        w->lost++;
        if (!w->dropped)
            gcr_lost(rt);
    }
    gcw_rest(rt, w);
    __atomic_store_n(&w->state, GCW_IDLE, __ATOMIC_RELAXED);
    t = js_cycles();
    w->t_check += t1 - t0;
    w->t_free += t - t1;
    gcw_longest(w, t - t0);
}
static void gcw_drop(JSRuntime *rt)
{
    if (rt->gco.worker != NULL)
        rt->gco.worker->dropped = true;
}
/* True: the worker sees to the cohorts. It may be slower than the program is: when too much waits, the JS thread does what is over. */
static bool gcw_in_reconcile(JSRuntime *rt)
{
    JSGCWorker *w = rt->gco.worker;
    const size_t much = max_int64(GCO_MUCH, js_old_size(rt) / 4);
    bool helped = false;
    int age;

    if (w == NULL || rt->gcp.on || rt->nursery == NULL)
        return false;
    if (__atomic_load_n(&w->state, __ATOMIC_ACQUIRE) == GCW_DONE)
        gcw_take(rt);
    for (age = GCO_AGES - 1; age >= 0; age--)
        while (gco_behind(rt, age) != 0) {
            const bool busy = __atomic_load_n(&w->state, __ATOMIC_RELAXED) != GCW_IDLE;
            const size_t behind = gco_behind(rt, age);

            if (busy && (behind < much || helped))
                break;
            if (rt->gco.passes[age] != 0) {
                rt->gco.passes[age]--;
                gco_skip(rt, age);
                continue;
            }
            if (busy) {
                w->helped++;
                helped = true;
                gco_look(rt, age, GCO_MAX_MIN + (uint32_t)min_int64((behind - much) / 64, GCO_MAX_MAX));     /* about so many bytes each */
            } else if (w->blind != 0) {
                w->blind--;
                gco_look(rt, age, UINT32_MAX);
            } else {
                gcw_ask(rt, age);
            }
        }
    return true;
}
static void gcw_begin(JSRuntime *rt)
{
    JSGCWorker *w;

    if (js_env("QJS_GC_WORKER") == NULL || rt->mf.js_malloc != js_def_malloc || (w = js_table_calloc(rt, 1, sizeof(*w))) == NULL)
        return;
    w->rt = rt;
    w->slot_cap = 1024;
    w->slot = js_table_calloc(rt, w->slot_cap, sizeof(*w->slot));
    w->at = js_table_calloc(rt, GCO_CHUNKS, sizeof(*w->at));
    w->at_cap = GCO_CHUNKS;
    if (gcw_key[0] == 0)
        gcw_keys();
    js_mutex_init(&w->lock);
    js_cond_init(&w->cond);
    if (w->slot == NULL || w->at == NULL || js_thread_create(&w->thread, (void (*)(void *))(void *)gcw_main, w, 0) != 0) {
        js_table_free(rt, w->slot);
        js_table_free(rt, w->at);
        js_table_free(rt, w);
        return;
    }
    rt->gco.worker = w;
}
static void gcw_end(JSRuntime *rt)
{
    JSGCWorker *w = rt->gco.worker;

    if (w == NULL)
        return;
    rt->gco.worker = NULL;
    js_mutex_lock(&w->lock);
    w->quit = true;
    js_cond_signal(&w->cond);
    js_mutex_unlock(&w->lock);
    js_thread_join(w->thread);
    if (w->state != GCW_IDLE)
        gcw_rest(rt, w);
    if (js_env("QJS_GC_STATS") != NULL)
        fprintf(stderr, "gc worker: %llu runs, %llu objects, %llu garbage, %llu not read, %llu changed, %llu lost, %llu by the JS thread; G cycles: JS thread asks %.3f, checks %.3f, frees %.3f, longest %.2f ms; worker %.3f\n",
                (unsigned long long)w->runs, (unsigned long long)w->seen, (unsigned long long)w->found, (unsigned long long)w->nots, (unsigned long long)w->changed, (unsigned long long)w->lost, (unsigned long long)w->helped,
                w->t_ask / 1e9, w->t_check / 1e9, w->t_free / 1e9, w->longest / 3e6, w->worker_t / 1e9);
    {
        void *const t[] = { w->map, w->next.v, w->member, w->place, w->at, w->box, w->edge, w->stk, w->bits, w->again, w->gone, w->out, w->print, w->shape, w->code, w->thing, w->slot, w->kind,
                            w->part, w->chunk, w->init, w->tmp };
        unsigned i;

        for (i = 0; i < countof(t); i++)
            js_table_free(rt, t[i]);
    }
    js_cond_destroy(&w->cond);
    js_mutex_destroy(&w->lock);
    js_table_free(rt, w);
}
