/* Garbage in cycles is looked for by age (JS_SetGCPieces).

   What outlives the nursery together was mostly made together, and dies together. So it stays together: what one or a few reconciles made old is a cohort, a list
   of its own. When a cohort has reached some age, a trial deletion is done among its objects alone: the references they hold on one another are taken out of the
   counts, and what still has one is held from outside and lives, with all it reaches. That is right for any set of objects, for what is not in it counts as a
   holder. The rest is garbage and freed at once. What lives joins an older cohort, which is looked at once more, and then the old objects, which only the search
   of the whole heap looks at. So an object is looked at a few times in its life, however large the heap is.

   It is one short stop in a reconcile: the nursery is empty and the registers are pinned, so the counts are exact, and the program changes nothing meanwhile.
   Nothing has to be noticed between two of them, and no store costs more for it. How many objects one stop looks at follows from the time it took before. */
#define GCO_BIG     4000            /* a container that holds more is no member: it would take too long. It holds what it holds from outside */
#define GCO_BIG_SLOW 200            /* and one of another kind than plain objects and arrays, that holds more than this */
#define GCO_UNIT    ((size_t)(gcp_small ? 0 : 256) << 10)     /* a cohort is closed when it is so large */
#define GCO_AGE_MIN ((size_t)(gcp_small ? 0 : 1024) << 10)       /* so much has to be made old after it before it is looked at: this, */
#define GCO_AGE_MAX ((size_t)64 << 20)      /* at most this, and never more than half of what lives */
#define GCO_PASS    3               /* where all that was made old lives, one cohort in four is looked at to see whether that is still so, */
#define GCO_PASS_MOST 255       /* and one in 256 at last while neither the second look nor the last search of the whole heap finds garbage */
#define GCO_OLDER   4               /* and so many times that for the second time */
#define GCO_MUCH    ((size_t)16 << 20)      /* so much may wait to be looked at while there is no time, or a quarter of what is in use */
#define GCO_MAX_MIN 2000            /* one stop looks at so many objects at least */
static uint32_t gco_max_max = 200000;
#define GCO_MAX_MAX gco_max_max

static int gco_dbg;

#if QJS_GC_WORKER_ABLE
static void gcw_begin(JSRuntime *rt);
static void gcw_end(JSRuntime *rt);
static void gcw_drop(JSRuntime *rt);
static bool gcw_in_reconcile(JSRuntime *rt);
#else
#define gcw_begin(rt) ((void)0)
#define gcw_end(rt) ((void)0)
#define gcw_drop(rt) ((void)0)
#define gcw_in_reconcile(rt) false
#endif

/* A cohort is done with. The next one can have its memory. */
static void gco_retire(JSRuntime *rt, GCOCohort *c)
{
    if (c->t.cap > 8192)
        gcr_free(rt, &c->t);
    c->next = rt->gco.spare;
    rt->gco.spare = c;
}

/* There are no cohorts any more: the next search of the whole heap is for everything. */
static void gco_whole(JSRuntime *rt)
{
    int i;

    if (!rt->gco.on)
        return;
    gcw_drop(rt);
    for (i = 0; i < GCO_AGES; i++) {
        while (rt->gco.age[i].first != NULL) {
            GCOCohort *c = rt->gco.age[i].first;

            rt->gco.age[i].first = c->next;
            gco_retire(rt, c);
        }
        rt->gco.age[i].last = NULL;
    }
    gc_fresh_flush(rt);
    rt->gco.open.n = 0;
    rt->gco.closed = rt->gco.made;
    rt->gco.all = true;
}

static void gco_tables_free(JSRuntime *rt);
static void gco_end(JSRuntime *rt)
{
    gcw_end(rt);
    gco_whole(rt);
    while (rt->gco.spare != NULL) {
        GCOCohort *c = rt->gco.spare;

        rt->gco.spare = c->next;
        gcr_free(rt, &c->t);
        js_table_free(rt, c);
    }
    gcr_free(rt, &rt->gco.next);
    gco_tables_free(rt);
    rt->gco.on = false;
}

static GCOCohort *gco_new(JSRuntime *rt)
{
    GCOCohort *c = rt->gco.spare;

    if (c != NULL)
        rt->gco.spare = c->next;
    else if ((c = js_table_calloc(rt, 1, sizeof(*c))) == NULL)
        return NULL;
    c->next = NULL;
    c->t.n = c->at = 0;
    c->unseen = false;
    c->stamp = c->born = rt->gco.made;
    return c;
}

static void gco_append(JSRuntime *rt, int age, GCOCohort *c)
{
    if (rt->gco.age[age].last != NULL)
        rt->gco.age[age].last->next = c;
    else
        rt->gco.age[age].first = c;
    rt->gco.age[age].last = c;
}

/* What has become old since the last time is a cohort when there is enough of it. */
static void gco_close(JSRuntime *rt)
{
    size_t bytes = rt->gco.made - rt->gco.closed;
    GCOCohort *c;
    GCNotes t;

    if (bytes < GCO_UNIT)
        return;
    gc_fresh_flush(rt);
    if (rt->gco.open.n == 0)
        return;
    rt->gco.closed = rt->gco.made;
    if ((c = gco_new(rt)) == NULL) {
        rt->gco.open.n = 0;
        gcr_lost(rt);
        return;
    }
    t = c->t;
    c->t = rt->gco.open;
    rt->gco.open = t;
    if (c->t.cap > c->t.n * 2 + 1024) {
        uint32_t *v = js_table_realloc(rt, c->t.v, (size_t)c->t.n * sizeof(*v));

        if (v != NULL) {
            c->t.v = v;
            c->t.cap = c->t.n;
        }
    }
    gco_append(rt, 0, c);
}

/* The kinds that can be members. Reads the first line of the object only. */
static inline bool gco_kind(const JSGCObjectHeader *gp)
{
    const JSObject *p = (const JSObject *)gp;

    switch (JS_GC_TYPE(gp)) {
    case JS_GC_OBJ_TYPE_VAR_REF:
    case JS_GC_OBJ_TYPE_ASYNC_FUNCTION:
        return true;
    case JS_GC_OBJ_TYPE_JS_OBJECT:
        return !JS_IS_GONE(p) && JS_CLASS(p) != JS_CLASS_C_FUNCTION && JS_CLASS(p) != JS_CLASS_FINALIZATION_REGISTRY; /* that has any number of entries */
    default:
        return false;
    }
}

/* Whether what it holds is few enough to be looked at, and freed, in one go. */
static bool gco_is_small(const JSGCObjectHeader *gp)
{
    const JSObject *p = (const JSObject *)gp;

    if (JS_GC_TYPE(gp) != JS_GC_OBJ_TYPE_JS_OBJECT)
        return true;
    if (JS_SHAPE(p)->prop_count > GCO_BIG_SLOW)
        return false;
    switch (JS_CLASS(p)) {
    case JS_CLASS_ARRAY:
        return !JS_ARR_GENERIC(p) || js_array_held(p) <= GCO_BIG_SLOW;
    case JS_CLASS_ARGUMENTS:
    case JS_CLASS_MAPPED_ARGUMENTS:
        return p->u.array.count <= GCO_BIG_SLOW;
    case JS_CLASS_MAP:
    case JS_CLASS_SET:
    case JS_CLASS_WEAKMAP:
    case JS_CLASS_WEAKSET:
        return p->u.map_state == NULL || p->u.map_state->record_count <= GCO_BIG_SLOW;
    default:
        return true;
    }
}

/* Whether it can be a member. One that has a mark is in the table of the search of the whole heap (gcp_touch), or is garbage that this has found. */
static inline bool gco_fits(JSGCObjectHeader *gp)
{
    JSObject *p = (JSObject *)gp;

    if (JS_RC(gp) <= 0 || JS_GC_IN_ZCT(gp) || JS_GC_ENROLLED(gp) || JS_GC_MARK(gp) ||
        (JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_JS_OBJECT && JS_RC_STAYS(gp)))
        return false;
    if (likely(JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_JS_OBJECT)) {
        switch (JS_CLASS(p)) {
        case JS_CLASS_OBJECT:
        case JS_CLASS_BYTECODE_FUNCTION:
            return !JO_T(p)->free_mark && JS_SHAPE(p)->prop_count <= GCO_BIG;
        case JS_CLASS_ARRAY:
            return !JO_T(p)->free_mark && JS_SHAPE(p)->prop_count <= GCO_BIG && (!JS_ARR_GENERIC(p) || js_array_held(p) <= GCO_BIG);
        default:
            return !JO_T(p)->free_mark && gco_kind(gp) && gco_is_small(gp);
        }
    }
    if (JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_VAR_REF)
        return ((JSVarRef *)gp)->is_detached;
    return JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_ASYNC_FUNCTION;
}

/* How often it was looked at: GCO_AGES when it is old. Objects that nobody made a cohort of yet have 0, and so have those that were never looked at for lack of time. */
static inline int gco_age(const JSGCObjectHeader *gp)
{
    const JSObject *p = (const JSObject *)gp;

    return likely(JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_JS_OBJECT) ? (JO_T(p)->gc_old ? GCO_AGES : JO_T(p)->gc_live) :
        JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_VAR_REF ? ((const JSVarRef *)gp)->gc_age : ((const JSAsyncFunctionData *)gp)->gc_age;
}
static inline void gco_set_age(JSGCObjectHeader *gp, int age)
{
    JSObject *p = (JSObject *)gp;

    if (likely(JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_JS_OBJECT)) {
        JO_T(p)->gc_live = age == 1;
        JO_T(p)->gc_old = age == GCO_AGES;
    } else if (JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_VAR_REF) {
        ((JSVarRef *)gp)->gc_age = age;
    } else {
        ((JSAsyncFunctionData *)gp)->gc_age = age;
    }
}

/* ---- a look ----

   The members of a look are known before the first is visited, and each has a place in a table: the cells of a chunk, or the blocks of an arena, have theirs in a
   row, so the address of an object says which (gco_place), and nothing of an object that only is referred to is read. A visit puts the count of the member there,
   and takes one away at the place of each member that it holds. Those references are noted, too. What has a count left is held from outside, and what lives with it
   follows from what is noted. So each member is visited once, and the counts of the objects themselves stay as they are, whatever the look finds.

   A dead one is visited once more to let go of what it holds that is not dead. Then its memory is given back. */

#define GCO_CHUNKS (Y_REGION_SZ / 65536)

/* How many places the cells of a chunk or the blocks of an arena need */
static uint32_t gco_cells(JSRuntime *rt, uint32_t r)
{
    uintptr_t e;

    if (r & GCR_CELL)
        return Y_SIDE_OF((uintptr_t)Y_BASE + ((uintptr_t)(r & ~GCR_CELL) >> GCR_CELL_BITS << 16))->n;
    e = rt->box[r >> GCR_BLOCK_BITS];
#if QJS_HEAD8
    if (GCB_KIND(e) == GCB_OBJ_PAGE)
        return ((JSObjPage *)GCB_PTR(e))->n_blocks;
#endif
    return GCB_KIND(e) == GCB_OBJS ? ((JSArena *)GCB_PTR(e))->n_blocks : GCB_KIND(e) == GCB_BLOCK;
}
static inline uint32_t gco_box(uint32_t r) { return r & GCR_CELL ? (r & ~GCR_CELL) >> GCR_CELL_BITS : GCO_CHUNKS + (r >> GCR_BLOCK_BITS); }
static inline uint32_t gco_in_box(uint32_t r) { return r & GCR_CELL ? r & ((1 << GCR_CELL_BITS) - 1) : r & ((1 << GCR_BLOCK_BITS) - 1); }

/* The place of an object, or 0: none of its chunk or arena is a member. */
static inline __attribute__((always_inline)) uint32_t gco_place(JSRuntime *rt, const void *p)
{
    uint32_t r, at;

    if (likely(Y_REG(p))) {
        const YChunk *c = Y_CHUNK_OF(p);

        at = rt->gco.at[((uintptr_t)c - (uintptr_t)Y_BASE) >> 16].first;
        return likely(at != 0) ? at + y_cell_index(c, p) : 0;
    }
    if (!rt->gco.blocks)
        return 0;
    r = gcr_of(p);
    at = rt->gco.at[gco_box(r)].first;
    return at != 0 ? at + gco_in_box(r) : 0;
}

static bool gco_table(JSRuntime *rt, void **t, uint32_t *cap, size_t need, size_t size)
{
    size_t n = *cap ? *cap : 4096;
    void *p;

    if (likely(need <= *cap))
        return true;
    while (n < need)
        n *= 2;
    if (n > UINT32_MAX / 2 || (p = js_table_realloc(rt, *t, n * size)) == NULL)
        return false;
    *t = p;
    *cap = (uint32_t)n;
    return true;
}
#define GCO_TABLE(f, need) gco_table(rt, (void **)&rt->gco.f, &rt->gco.f##_cap, (need), sizeof(*rt->gco.f))

static void gco_tables_free(JSRuntime *rt)
{
    js_table_free(rt, rt->gco.at);
    js_table_free(rt, rt->gco.place);
    js_table_free(rt, rt->gco.edge);
    js_table_free(rt, rt->gco.out);
    js_table_free(rt, rt->gco.bits);
    js_table_free(rt, rt->gco.member);
    js_table_free(rt, rt->gco.stk);
    js_table_free(rt, rt->gco.box);
    rt->gco.edge = rt->gco.stk = rt->gco.box = NULL;
    rt->gco.at = NULL;
    rt->gco.place = NULL;
    rt->gco.member = NULL;
    rt->gco.out = NULL;
    rt->gco.bits = NULL;
    rt->gco.out_cap = rt->gco.bits_cap = 0;
    rt->gco.at_cap = rt->gco.place_cap = rt->gco.edge_cap = rt->gco.member_cap = rt->gco.stk_cap = rt->gco.box_cap = 0;
}

/* The objects of a cohort are to be members, as far as their numbers go. */
static bool gco_enter(JSRuntime *rt, const GCNotes *t)
{
    uint32_t i;

    if (!GCO_TABLE(member, (size_t)rt->gco.n + t->n + 1) || !GCO_TABLE(stk, (size_t)rt->gco.n + t->n + 1))
        return false;
    for (i = 0; i < t->n; i++) {
        const uint32_t r = t->v[i], b = gco_box(r);
        GCOBox *x = &rt->gco.at[b];
        uint32_t at;
        uint64_t *w;

        if (i + 16 < t->n && !(t->v[i + 16] & GCR_CELL))
            __builtin_prefetch(GCB_PTR(rt->box[t->v[i + 16] >> GCR_BLOCK_BITS]), 0, 3);
        if (x->first == 0) {
            uint32_t n = gco_cells(rt, r);

            if (n == 0)
                continue;
            if (!GCO_TABLE(place, (size_t)rt->gco.place_n + n) || !GCO_TABLE(box, (size_t)rt->gco.box_n + 1) ||
                !GCO_TABLE(bits, (size_t)rt->gco.bits_n + (n + 63) / 64))
                return false;
            rt->gco.box[rt->gco.box_n++] = b;
            x->first = rt->gco.place_n;
            x->n = n;
            memset(rt->gco.place + x->first, 0, n * sizeof(*rt->gco.place));
            rt->gco.place_n += n;
            x->bits = rt->gco.bits_n;
            rt->gco.bits_n += (n + 63) / 64;
            memset(rt->gco.bits + x->bits, 0, (n + 63) / 64 * sizeof(*rt->gco.bits));
            rt->gco.blocks |= !(r & GCR_CELL);
        }
        at = gco_in_box(r);
        if (unlikely(at >= x->n))           /* there are larger cells by now, and fewer */
            continue;
        w = &rt->gco.bits[x->bits + at / 64];
        rt->gco.n += !(*w >> at % 64 & 1);
        *w |= 1ull << at % 64;
    }
    return true;
}
/* They get their numbers in the order of their addresses, in which they are visited and freed: memory is read fastest that way. */
static void gco_number(JSRuntime *rt)
{
    uint32_t i, k, n = 0;

    for (i = 0; i < rt->gco.box_n; i++) {
        const uint32_t b = rt->gco.box[i], r = b < GCO_CHUNKS ? GCR_CELL | b << GCR_CELL_BITS : (b - GCO_CHUNKS) << GCR_BLOCK_BITS;
        const GCOBox *x = &rt->gco.at[b];
        GCOPlace *q = rt->gco.place + x->first;

        for (k = 0; k < x->n; k += 64) {
            uint64_t w;

            for (w = rt->gco.bits[x->bits + k / 64]; w != 0; w &= w - 1) {
                const uint32_t at = k + (uint32_t)ctz64(w);

                rt->gco.member[n].r = r | at;
                rt->gco.member[n].at = x->first + at;
                q[at].member = ++n;
            }
        }
    }
    assert(n == rt->gco.n);
}

/* How a member that is dead lets go of what it holds: that was all noted when it was visited; it is read again; or its class does it. GCO_NOT: it is none after all. */
enum { GCO_PLAIN, GCO_READ, GCO_CLASS, GCO_NOT };

/* A member holds `c`, an object or a variable. False: that is no member. */
static inline __attribute__((always_inline)) bool gco_edge(JSRuntime *rt, const void *c)
{
    const uint32_t at = gco_place(rt, c);

    if (at == 0 || rt->gco.place[at].member == 0)
        return false;
    rt->gco.place[at].left--;
    if (unlikely(rt->gco.edge_n == rt->gco.edge_cap) && !GCO_TABLE(edge, (size_t)rt->gco.edge_n + 1)) {
        rt->gco.failed = true;
        return true;
    }
    rt->gco.edge[rt->gco.edge_n++] = at;
    rt->gco.failed |= rt->gco.edge_n >> 28 != 0;
    return true;
}
static inline __attribute__((always_inline)) void gco_out(JSRuntime *rt, JSValue v)
{
    if (unlikely(rt->gco.out_n == rt->gco.out_cap) && !GCO_TABLE(out, (size_t)rt->gco.out_n + 1)) {
        rt->gco.failed = true;
        return;
    }
    rt->gco.out[rt->gco.out_n++] = v;
}
static void gco_edge_marked(JSRuntime *rt, JSGCObjectHeader *c)
{
    if (gc_noted_kind(JS_GC_TYPE(c)))
        gco_edge(rt, c);
}

/* A prototype that is made when it is first asked for: only a reference to the realm belongs to that. */
static inline bool gco_plain_init(JSProperty *pr)
{
#if QJS_NAN_BOXING64
    return (pr->u.init & 3) == JS_AUTOINIT_ID_PROTOTYPE;
#else
    return (pr->u.init.realm_and_id & 3) == JS_AUTOINIT_ID_PROTOTYPE;
#endif
}

/* Calls REF with each counted value that `gp` holds, a variable under the tag of an object, and INIT with each property that is a prototype not made yet; or does
   OTHER and is done, when it is of a kind, or holds something, that only its class knows. */
#define GCO_EACH(gp, v, pr_, REF, INIT, OTHER) do { \
        JSObject *o_ = (JSObject *)(gp); \
        JSShape *sh_; \
        JSShapeProperty *prs_; \
        int i_, n_; \
        if (JS_GC_TYPE(gp) != JS_GC_OBJ_TYPE_JS_OBJECT) { \
            JSValue v; \
            if (JS_GC_TYPE(gp) != JS_GC_OBJ_TYPE_VAR_REF) { OTHER; } \
            v = ((JSVarRef *)(gp))->value; \
            if (JS_VALUE_HAS_REF_COUNT(v)) { REF; } \
            break; \
        } \
        if (JO_T(o_)->has_weak_ref || (JS_CLASS(o_) != JS_CLASS_OBJECT && JS_CLASS(o_) != JS_CLASS_ARRAY && JS_CLASS(o_) != JS_CLASS_BYTECODE_FUNCTION)) { OTHER; } \
        sh_ = JS_SHAPE(o_); \
        prs_ = get_shape_prop(sh_); \
        n_ = sh_->prop_count; \
        if (JS_NARROW(sh_)) \
            JS_EACH_WORD(o_, n_, v, REF;); \
        else for (i_ = 0; i_ < n_; i_++) { \
            if (likely(!(prs_[i_].flags & JS_PROP_TMASK))) { \
                JSValue v = JS_PROPS(o_)[i_].u.value; \
                if (JS_VALUE_HAS_REF_COUNT(v)) { REF; } \
            } else { \
                JSProperty *pr_ = &JS_PROPS(o_)[i_]; \
                if ((prs_[i_].flags & JS_PROP_TMASK) != JS_PROP_AUTOINIT || !gco_plain_init(pr_)) { OTHER; } \
                INIT; \
            } \
        } \
        if (JS_CLASS(o_) == JS_CLASS_ARRAY) { \
            JSValue *e_ = JS_ARR_REFS_RD(o_); \
            if (e_ != NULL) \
                JS_EACH_COUNTED(e_, js_array_held(o_), v, REF;); \
        } else if (JS_CLASS(o_) == JS_CLASS_BYTECODE_FUNCTION) { \
            JSVarRef **vr_ = o_->u.func.var_refs; \
            if (o_->u.func.home_object != NULL) { JSValue v = JS_MKPTR(JS_TAG_OBJECT, o_->u.func.home_object); REF; } \
            if (vr_ != NULL) \
                for (i_ = 0; i_ < o_->u.func.function_bytecode->closure_var_count; i_++) \
                    if (vr_[i_] != NULL) { JSValue v = JS_MKPTR(JS_TAG_OBJECT, vr_[i_]); REF; } \
        } \
    } while (0)

/* Notes what the member holds, and returns how it lets go of it. */
static inline int gco_visit(JSRuntime *rt, JSGCObjectHeader *gp, uint32_t i)
{
    const uint32_t from = rt->gco.member[i].from;
    int how = GCO_PLAIN;

    GCO_EACH(gp, v, pr, { if (JS_VALUE_GET_TAG(v) != JS_TAG_OBJECT || !gco_edge(rt, JS_VALUE_GET_PTR(v))) gco_out(rt, v); }, ((void)pr, how = GCO_READ), goto other);
    return how;
other:
    rt->gco.out_n = rt->gco.member[i].out;
    while (rt->gco.edge_n > from)
        rt->gco.place[rt->gco.edge[--rt->gco.edge_n]].left++;
    if (!mark_children_as(rt, gp, gco_edge_marked, false))
        mark_children(rt, gp, gco_edge_marked);
    return GCO_CLASS;
}

#define GCO_FAR     12
/* The lines of an object that is soon visited */
static inline void gco_ahead(JSRuntime *rt, uint32_t r)
{
    uint8_t *p = gcr_where(rt, r);
    uint32_t size, k;

    if (p == NULL)
        return;
    size = r & GCR_CELL ? Y_SIDE_OF(Y_CHUNK_OF(p))->stride : 64;
    for (k = 0; k < size && k < 256; k += 64)
        __builtin_prefetch(js_rc(p + k), 1, 3);
}

static inline void gco_let_go(JSRuntime *rt, JSValue v)
{
    void *c = JS_VALUE_GET_PTR(v);

    /* a variable of a frame that still runs has no type of its own */
    if (JS_VALUE_GET_TAG(v) == JS_TAG_OBJECT && (JS_GC_TYPE(c) == JS_GC_OBJ_TYPE_VAR_REF || JS_GC_TYPE(c) == JS_GC_OBJ_NONE))
        free_var_ref(rt, c);
    else if (js_rc_drop(c))
        js_free_value_rt(rt, v);
}
static no_inline void gco_release_read(JSRuntime *rt, JSGCObjectHeader *gp)
{
    GCO_EACH(gp, v, pr, {
        const uint32_t at = JS_VALUE_GET_TAG(v) == JS_TAG_OBJECT ? gco_place(rt, JS_VALUE_GET_PTR(v)) : 0;

        if (at == 0 || rt->gco.place[at].member == 0 || rt->gco.place[at].left != 0)
            gco_let_go(rt, v);
    }, free_property(rt, pr, JS_PROP_AUTOINIT), abort());
}
/* Lets go of all that the dead member holds and that is not dead, but of its shape and its bytecode. */
static inline void gco_release(JSRuntime *rt, const GCOMember *m)
{
    uint32_t k;

    if (unlikely(m->how != GCO_PLAIN)) {
        gco_release_read(rt, gcr_where(rt, m->r));
        return;
    }
    for (k = m->from; k < m[1].from; k++) {
        const GCOPlace *q = &rt->gco.place[rt->gco.edge[k]];

        if (q->left != 0)
            gco_let_go(rt, JS_MKPTR(JS_TAG_OBJECT, gcr_where(rt, rt->gco.member[q->member - 1].r)));
    }
    for (k = m->out; k < m[1].out; k++)
        gco_let_go(rt, rt->gco.out[k]);
}

/* `p` is dead and has let go of all but its shape and bytecode: it lets go of these, and of the memory beside its own. */
static inline void gco_drop(JSRuntime *rt, JSGCObjectHeader *gp, JSFreeAcc *acc)
{
    assert(!JS_GC_IN_ZCT(gp));          /* else it is in a list of what waits to be freed */
    JSObject *p = (JSObject *)gp;

    if (JS_GC_TYPE(gp) == JS_GC_OBJ_TYPE_JS_OBJECT) {
        JSShape *sh = JS_SHAPE(p);

        if (JS_SHAPE_OUTGROWN(sh))
            js_free_block_acc(rt, (void *)JS_FIELDS_AT(p), acc);
        if (JS_CLASS(p) == JS_CLASS_ARRAY) {
            if (!JS_VALUES_INSIDE(p) && JS_ARR_RAW(p) != NULL)
                js_free_block_acc(rt, JS_ARR_RAW(p), acc);
        } else if (JS_CLASS(p) == JS_CLASS_BYTECODE_FUNCTION) {
            JSFunctionBytecode *b = p->u.func.function_bytecode;

#if QJS_JIT
            if (b->jit_self == p)
                b->jit_self = NULL;
#endif
            if (p->u.func.var_refs != NULL && !JS_REFS_INSIDE(p))
                js_free_block_acc(rt, p->u.func.var_refs, acc);
            JS_FreeValueRT(rt, JS_MKPTR(JS_TAG_FUNCTION_BYTECODE, b));
        }
        /* last: the class of the object may be read from it */
        if (unlikely(--JS_REF_COUNT(sh) <= 0))
            js_free_shape0(rt, sh);
    }
}
/* So many old objects of the chunk, whose bits are cleared already, are gone. */
static void gco_cells_gone(JSRuntime *rt, YChunk *c, uint32_t n)
{
    YSide *sd = Y_SIDE_OF(c);
    YNursery *yn = rt->nursery;

    yn->cnt[4] += n;
    yn->livecells -= n;
    sd->live -= n;
    if (c->ymode)
        return;                 /* the collection of the nursery looks at it */
    if (sd->live == 0)
        y_chunk_release(c);
    else if (sd->live <= sd->few)
        y_chunk_has_room(yn, c);
}
/* The memory of the members gco.stk[0 .. n), which are dead and in the order of their addresses, is given back: that of cells a chunk at a time. */
static void gco_drop_all(JSRuntime *rt, uint32_t n, JSFreeAcc *acc)
{
    const GCOMember *m = rt->gco.member;
    const uint32_t *s = rt->gco.stk;
    uint32_t i, k, end, box;

    for (i = 0; i < n; i = end) {
        YChunk *c;
        uint64_t *occ, gone = 0;
        uint32_t word = 0, stride;
        uint8_t *at;

        box = gco_box(m[s[i]].r);
        if (box >= GCO_CHUNKS) {
            JSGCObjectHeader *p = gcr_where(rt, m[s[i]].r);

            gco_drop(rt, p, acc);
            js_free_block_acc(rt, p, acc);
            end = i + 1;
            continue;
        }
        c = (YChunk *)((uintptr_t)Y_BASE + ((uintptr_t)box << 16));
        occ = Y_OCC_OF(c);
        stride = Y_SIDE_OF(c)->stride;
        at = (uint8_t *)c + 64 + offsetof(JSMallocBlockHeader, user_data);
        for (end = i; end < n && gco_box(m[s[end]].r) == box; end++) {
            k = gco_in_box(m[s[end]].r);
            if (end + 8 < n)
                __builtin_prefetch(js_rc(at + (size_t)gco_in_box(m[s[end + 8]].r) * stride), 1, 3);
            gco_drop(rt, (JSGCObjectHeader *)(void *)(at + (size_t)k * stride), acc);
            if (k / 64 != word) {
                occ[word] &= ~gone;
                gone = 0;
                word = k / 64;
            }
            gone |= 1ull << k % 64;
        }
        occ[word] &= ~gone;
        gco_cells_gone(rt, c, end - i);
    }
}

#define GCO_PART(k) do { uint64_t c_ = js_cycles(); rt->gco.st_part[k] += c_ - part_t; part_t = c_; } while (0)

/* Frees the dead members whose class does it, member[i] for i of gco.stk[0 .. n), as gc_free_cycles does. What they held that is no garbage of this look and has no
   reference left is parked or put aside for a later piece (js_free_value_rt_slow). */
static no_inline void gco_free(JSRuntime *rt, uint32_t n)
{
    uint32_t i, k = 0;

    assert(rt->gc_shells == NULL || rt->gcp.phase >= GCP_FREE);
    rt->gc_phase = JS_GC_PHASE_REMOVE_CYCLES;
    rt->gcp.freeing = true;
    for (i = 0; i < n; i++) {
        JSGCObjectHeader *p = gcr_where(rt, rt->gco.member[rt->gco.stk[i]].r);

        JS_SET_GC_MARK(p, 1);
        if (JS_GC_TYPE(p) == JS_GC_OBJ_TYPE_JS_OBJECT)
            rt->gco.stk[k++] = rt->gco.stk[i];          /* anything else goes with the last object that holds it, and its number too */
    }
    for (i = 0; i < k; i++) {
        JSGCObjectHeader *p = gcr_where(rt, rt->gco.member[rt->gco.stk[i]].r);

        JO_T(((JSObject *)p))->gc_cut = 0;
        free_object(rt, (JSObject *)p);
    }
    rt->gc_phase = JS_GC_PHASE_NONE;
    rt->gcp.freeing = false;
    /* those of a search of the whole heap can still be named by garbage of it */
    while (rt->gcp.phase < GCP_FREE && gc_shell_free(rt))
        ;
}

/* The members gco.stk[0 .. n) are dead, of which the last `other` are freed by their class. */
static no_inline void gco_dead(JSRuntime *rt, uint32_t n, uint32_t other)
{
    const GCOMember *m = rt->gco.member;
    uint32_t *s = rt->gco.stk, i, plain = n - other;
    JSFreeAcc acc = { 0 };
    uint64_t part_t = js_cycles();

    /* The registers are pinned: whatever falls to zero is freed at once, as in the reconcile that this is part of. */
    rt->drc_in_reconcile = 1;
    rt->gc_phase = JS_GC_PHASE_DECREF;
    for (i = 0; i < plain; i++) {
        gco_release(rt, &m[s[i]]);
    }
    GCO_PART(2);
    if (other != 0) {
        for (i = 0; i < plain; i++)
            js_rc_up(gcr_where(rt, m[s[i]].r));        /* what is freed now lets go of it, and it is not the last one to have it */
        rt->drc_in_reconcile = 0;
        rt->gco.stk += plain;
        gco_free(rt, other);
        rt->gco.stk -= plain;
        rt->drc_in_reconcile = 1;
        rt->gc_phase = JS_GC_PHASE_DECREF;
        GCO_PART(3);
    }
    gco_drop_all(rt, plain, &acc);
    rt->malloc_state.malloc_count -= acc.count;
    rt->malloc_state.malloc_size -= acc.size;
    rt->gc_phase = JS_GC_PHASE_NONE;
    GCO_PART(4);
    if (rt->zero.n != 0)
        free_zero_refcount(rt);
    if (gcp_busy(rt))
        gcp_dead_free(rt);          /* still as a part of the reconcile: in pieces, and what falls to zero is hidden until it is freed */
    rt->drc_in_reconcile = 0;
    GCO_PART(5);
}

/* So much has to be made old after a cohort of this age before it is looked at. */
static inline uint64_t gco_need(JSRuntime *rt, int age) { return age == 0 ? rt->gco.wait : (uint64_t)rt->gco.wait * GCO_OLDER; }

/* When to look next, after `dead` of `n` were garbage */
static void gco_pace(JSRuntime *rt, uint32_t n, uint32_t dead)
{
    size_t longest = min_int64(GCO_AGE_MAX, max_int64(GCO_AGE_MIN, js_old_size(rt) / 2));

    if (rt->gco.fixed)
        return;
    /* To visit what lives is work for nothing: no more than about a quarter of it may be that, unless so much would pile up meanwhile. */
    if (n - dead > n / 4)
        rt->gco.wait += rt->gco.wait / 2;
    else if (n - dead < n / 8)
        rt->gco.wait -= rt->gco.wait / 16;
    rt->gco.wait = max_int64(GCO_AGE_MIN, min_int64(rt->gco.wait, longest));
}

/* What a look at this age says about the next ones */
static void gco_learn(JSRuntime *rt, int age, uint32_t n, uint32_t dead)
{
    if (age == 1)
        rt->gco.late = dead > n / 8;
    rt->gco.pass[age] = dead > (age == 0 ? n / 64 : n / 16) ? 0 : min_int(rt->gco.pass[age] * 2 + 1, rt->gco.late || rt->gco.hidden ? GCO_PASS : GCO_PASS_MOST);
    rt->gco.passes[age] = rt->gco.pass[age];
    if (age == 0) {                     /* y_site_eval */
        if (dead > n / 4)
            rt->gco.die = true;
        else if (dead < n / 16)
            rt->gco.die = false;
        if (dead > n / 2)
            rt->gco.soon = true;
        else if (dead < n / 4)
            rt->gco.soon = false;
    }
}

/* About gco.max objects of this age are looked at: the cohorts that are due, the oldest first. At most about `most` of them. */
static void gco_look(JSRuntime *rt, int age, uint32_t most)
{
    GCOCohort *c;
    GCOMember *m;
    GCOPlace *at;
    uint32_t i, n, k, sp = 0, seen = 0, dead = 0, other = 0, not = 0, live, max = rt->gco.max;
    uint64_t t = js_cycles(), part_t = t;
    bool unseen = false;
    const bool all = !rt->gcp.on;

    rt->gco.n = rt->gco.box_n = rt->gco.edge_n = rt->gco.out_n = rt->gco.bits_n = rt->gco.next.n = 0;
    rt->gco.place_n = 1;
    rt->gco.failed = rt->gco.blocks = false;
    if (!GCO_TABLE(at, GCO_CHUNKS + (size_t)rt->box_n) || (rt->gco.at_zero < rt->gco.at_cap &&
        (memset(rt->gco.at + rt->gco.at_zero, 0, (rt->gco.at_cap - rt->gco.at_zero) * sizeof(*rt->gco.at)), rt->gco.at_zero = rt->gco.at_cap, false)))
        return;
    /* With all that is younger, unless the time is short: of a cycle whose parts became old one after the other, all have to be there. */
    for (k = all ? 0 : age; k <= (uint32_t)age; k++) {
        while (rt->gco.n < (all ? most : max) && (c = rt->gco.age[k].first) != NULL && (k < (uint32_t)age || rt->gco.made - c->stamp >= gco_need(rt, age))) {
            unseen |= c->unseen;
            if (!gco_enter(rt, &c->t))
                gcr_lost(rt);           /* those that have no place are looked at with the whole heap */
            rt->gco.age[k].first = c->next;
            if (c->next == NULL)
                rt->gco.age[k].last = NULL;
            gco_retire(rt, c);
        }
    }
    gco_number(rt);
    n = rt->gco.n;
    m = rt->gco.member;
    at = rt->gco.place;
    for (i = 0; i < n; i++) {
        JSGCObjectHeader *p;
        GCOPlace *q;
        int has;

        if (i + GCO_FAR < n)
            gco_ahead(rt, m[i + GCO_FAR].r);
        p = gcr_object(rt, m[i].r);
        q = &at[m[i].at];
        m[i].from = rt->gco.edge_n;
        m[i].out = rt->gco.out_n;
        m[i].how = GCO_NOT;
        /* what was made at the place of another object has a number of its own in a cohort of its age */
        if (p == NULL || ((has = gco_age(p)) != age && (has > age || (!unseen && !all))) || !gco_fits(p)) {
            if (p != NULL && !JS_GC_ENROLLED(p))
                gco_set_age(p, max_int(gco_age(p), age + 1));
            q->left = INT32_MAX / 2;    /* as if held from outside */
            not++;
            continue;
        }
        gco_set_age(p, has + 1);
        m[i].age = has;
        q->left += js_gc_rc(p);
        m[i].how = gco_visit(rt, p, i);
        seen++;
    }
    m[n].from = rt->gco.edge_n;
    m[n].out = rt->gco.out_n;
    GC_TRACE_LOOKED(seen);
    GCO_PART(0);
    if (!rt->gco.failed) {
        uint32_t *s = rt->gco.stk, *edge = rt->gco.edge;

        for (i = 0; i < n; i++) {
            const GCOPlace *q = &at[m[i].at];

            s[sp] = i;
            sp += q->left != 0;
        }
        for (live = sp; sp != 0;) {
            i = s[--sp];
            for (k = m[i].from; k < m[i + 1].from; k++) {
                GCOPlace *q = &at[edge[k]];

                if (q->left == 0) {
                    q->left = 1;
                    s[sp++] = q->member - 1;
                    live++;
                }
            }
        }
        live -= not;
        if (live != seen) {
            /* those of each way to be freed from an end of their own */
            for (i = 0, k = seen - live; i < n; i++) {
                const GCOPlace *q = &at[m[i].at];

                if (q->left != 0)
                    continue;
                if (m[i].how == GCO_CLASS)
                    s[--k] = i;
                else
                    s[dead++] = i;
            }
            other = seen - live - dead;
            dead += other;
        }
        for (i = 0; (all || age + 1 < GCO_AGES) && i < n; i++)
            if (m[i].how != GCO_NOT && m[i].age + 1 < GCO_AGES && at[m[i].at].left != 0)
                gcr_add(rt, &rt->gco.next, m[i].r);
    }
    GCO_PART(1);
    if (dead != 0)
        gco_dead(rt, dead, other);
    for (i = 0; i < rt->gco.box_n; i++)
        rt->gco.at[rt->gco.box[i]].first = 0;
    n = seen;                           /* none: all died before, and the next cohorts may be passed over as where no garbage was found */
    live = n - dead;
    rt->gco.st_n[age]++;
    rt->gco.st_seen[age] += n;
    rt->gco.st_dead[age] += dead;
    /* what lives waits for the next time together with what was looked at before it */
    if (rt->gco.next.n != 0) {
        const GCNotes *next = &rt->gco.next;
        const int to = all ? 1 : age + 1;

        c = rt->gco.age[to].last;
        if ((c == NULL || c->unseen || c->t.n + live > max || rt->gco.made - c->born > gco_need(rt, to) / 2) && (c = gco_new(rt)) != NULL)
            gco_append(rt, to, c);
        if (c != NULL) {
            for (i = 0; i < next->n; i++)
                gcr_add(rt, &c->t, next->v[i]);
            c->stamp = rt->gco.made;
        } else {
            gcr_lost(rt);
        }
    }
    gco_learn(rt, age, n, dead);
    if (all || age == 0)
        gco_pace(rt, n, dead);
    t = js_cycles() - t;
    rt->gco.st_t += t;
    rt->gco.st_look_t += t;
    if (t > rt->gco.st_most)
        rt->gco.st_most = t;
    if (n >= max || t > rt->gcp.slice) {
        uint64_t k = (uint64_t)n * rt->gcp.slice / (t + 1);

        max = k < max / 2 ? max / 2 : k > (uint64_t)max * 2 ? max * 2 : (uint32_t)k;
        rt->gco.max = max < GCO_MAX_MIN ? GCO_MAX_MIN : max > GCO_MAX_MAX ? GCO_MAX_MAX : max;
    }
}

/* So much was made old since the first cohort of this age became due that nobody has come to yet: 0 if none is due. */
static size_t gco_behind(JSRuntime *rt, int age)
{
    const GCOCohort *c = rt->gco.age[age].first;
    uint64_t by;

    if (c == NULL || (by = rt->gco.made - c->stamp) < gco_need(rt, age))
        return 0;
    return by - gco_need(rt, age) + 1;
}
/* The first cohort of this age is old, unseen; where garbage is found late, it waits for the second look. */
static void gco_skip(JSRuntime *rt, int age)
{
    GCOCohort *c = rt->gco.age[age].first;

    rt->gco.age[age].first = c->next;
    if (c->next == NULL)
        rt->gco.age[age].last = NULL;
    if (rt->gco.late && age + 1 < GCO_AGES) {
        c->next = NULL;
        c->unseen = true;
        c->born = c->stamp = rt->gco.made;
        gco_append(rt, age + 1, c);
        return;
    }
    rt->gco.all = true;                 /* its objects do not have the age of old ones */
    gco_retire(rt, c);
}
static bool gco_wants(JSRuntime *rt)
{
    int age;

    for (age = 0; age < GCO_AGES; age++)
        if (gco_behind(rt, age) != 0)
            return true;
    return false;
}

/* In a reconcile, the nursery empty, the registers pinned and nothing parked. This has what is left of the reconcile's time, and once a piece. When too much waits
   it goes on until it has looked at more than was made old since the last time: then no more than that piles up, however fast the program is. */
static void gco_in_reconcile(JSRuntime *rt)
{
    size_t looked = 0, much = max_int64(GCO_MUCH, js_old_size(rt) / 4), behind;
    uint64_t end = js_cycles() + rt->gcp.slice * 3, own = js_cycles() + rt->gcp.slice / 2;
    const uint64_t from = js_cycles();
    bool whole = rt->gcp.phase != GCP_IDLE;     /* a search of the whole heap takes the time of the pieces: this has some of its own then, or it would fall behind */
    uint64_t seen;
    int age;

    gco_close(rt);
    if (!gco_able(rt) || rt->gcp.ending)
        return;
    if (gcw_in_reconcile(rt))
        return;
    for (age = rt->gcp.on ? 0 : GCO_AGES - 1; (unsigned)age < GCO_AGES; ) {
        if ((behind = gco_behind(rt, age)) == 0) {
            age += rt->gcp.on ? 1 : -1;
            continue;
        }
        if (rt->gco.passes[age] != 0 && !rt->gco.fixed && !gcp_small) {
            rt->gco.passes[age]--;
            gco_skip(rt, age);
            continue;
        }
        if (rt->gcp.on && (whole ? js_cycles() >= own : gcp_over(rt))) {
            /* the reconcile itself has taken the time: once in a row it can wait */
            if (looked == 0 && behind < much && !rt->gco.waited && !whole) {
                rt->gco.waited = true;
                return;
            }
            if (looked != 0 && (behind < much || !rt->gco.die || looked > rt->gco.fresh * 2 || (js_cycles() > end && behind < much * 2)))
                break;
        }
        seen = rt->gco.st_seen[age];
        gco_look(rt, age, UINT32_MAX);
        looked += (rt->gco.st_seen[age] - seen + 1) * 64;       /* about so many bytes */
    }
    rt->gco.waited = false;
#if QJS_EMBED
    if (looked != 0 && rt->gcp.on)      /* without pieces nobody is told of looks */
        js_embed_collected(rt, false, js__hrtime_ns() - (js_cycles() - from) / 3, js_cycles() - from);
#endif
    /* What was made old of late lives: to look at all of it would be long stops for nothing. It counts as old, where the search of the whole heap finds what dies. */
    if (!rt->gco.die && !rt->gco.fixed)
        while (gco_behind(rt, 0) >= much)
            gco_skip(rt, 0);
}

static void gco_begin(JSRuntime *rt)
{
    int i;

    if (rt->gco.on)
        return;
    for (i = 0; i < GCO_AGES; i++)
        rt->gco.age[i].first = rt->gco.age[i].last = NULL;
    gco_dbg = js_env("GCO_DBG") != NULL;

    rt->gco.wait = (size_t)(js_env("GCO_W") ? atoi(js_env("GCO_W")) : gcp_small ? 0 : 4) << 20;
    rt->gco.fixed = js_env("GCO_W") != NULL;
    rt->gco.max = 8000;
    rt->gco.rare = GCO_RARE;
    rt->gco.whole = rt->gco.made + rt->gco.taken;
    if (js_env("GCO_MAXN")) gco_max_max = atoi(js_env("GCO_MAXN"));
    rt->gco.on = true;
    gco_whole(rt);                      /* what there is may be of any age */
    gcw_begin(rt);
}

static void gco_note_stop(JSRuntime *rt, uint64_t t)
{
    int i = 0;

    while (i < 7 && t > (uint64_t)3000000 << i)
        i++;
    rt->gco.st_stops[i]++;
    rt->gco.st_rec += t;
    rt->gco.st_young_t += rt->gcp.young_t;
    if (t > rt->gco.st_young)
        rt->gco.st_young = t;
    if (gco_dbg && t > 15000000)
        fprintf(stderr, "held: stop %.2f ms: nursery %.2f (%u of %u lived), freeing %u parked %.2f, looks %.2f, room %u\n", t / 3e6, rt->gcp.young_t / 3e6, rt->gco.st_young_n,
                rt->gco.st_young_c, rt->gco.st_dead_n, rt->gco.st_dead_t / 3e6, rt->gco.st_look_t / 3e6, rt->nursery ? rt->nursery->max : 0);
}

static void gco_stats(JSRuntime *rt)
{
    int i;

    if (!rt->gco.on)
        return;
    {
        static const char *const what[] = { "find", "live", "special", "-", "free", "let go", "rest" };
        fprintf(stderr, "gc age parts, G cycles: nursery %.3f, parked %.3f (%" PRIu64 " objects)", rt->gco.st_young_t / 1e9, rt->gco.st_dead_all / 1e9, rt->gco.st_dead_nall);
        for (i = 0; i < 7; i++)
            fprintf(stderr, ", %s %.3f", what[i], rt->gco.st_part[i] / 1e9);
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "gc age stops up to 1 2 4 8 ... ms:");
    for (i = 0; i < 8; i++)
        fprintf(stderr, " %" PRIu64, rt->gco.st_stops[i]);
    fprintf(stderr, "; longest %.2f ms, all %.3f G, of it nursery %.3f G; its room now %u chunks\n", rt->gco.st_young / 3e6, rt->gco.st_rec / 1e9, rt->gco.st_young_t / 1e9, rt->nursery ? rt->nursery->max : 0);
    for (i = 0; i < GCO_AGES; i++)
        fprintf(stderr, "gc age %d: %" PRIu64 " looks, %" PRIu64 " objects, %" PRIu64 " garbage\n", i, rt->gco.st_n[i], rt->gco.st_seen[i], rt->gco.st_dead[i]);
    fprintf(stderr, "gc ages: %.3f G cycles, longest %.2f ms, made old %.1f MB, wait %.1f MB, at most %u objects\n", (double)rt->gco.st_t / 1e9,
            (double)rt->gco.st_most / 3e6, (double)rt->gco.made / 1048576, (double)rt->gco.wait / 1048576, rt->gco.max);
}

#if QJS_GC_WORKER_ABLE
#include "quickjs-gcworker.inc"
#endif
