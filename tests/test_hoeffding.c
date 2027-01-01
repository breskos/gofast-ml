/* SPDX-License-Identifier: Apache-2.0 */
/* Online trees and forests against reference data. */
#include "support.h"
#include "gofast/hoeffding.h"
#include "gofast/persist.h"
#define N 3000
static char key[64];
static const char *join(const char *a, const char *b) { snprintf(key, sizeof key, "%s.%s", a, b); return key; }
static void allocate(gf_hoeffding_storage *s) {
    s->nodes = malloc(s->node_count*sizeof *s->nodes); s->leaves = malloc(s->leaf_count*sizeof *s->leaves); s->histograms = malloc(s->histogram_count*sizeof *s->histograms);
    s->doubles = malloc(s->double_count*sizeof *s->doubles); s->indices = malloc(s->index_count*sizeof *s->indices); CHECK(s->nodes && s->leaves && s->histograms && s->doubles && s->indices);
}
static void release(gf_hoeffding_storage *s) { free(s->nodes); free(s->leaves); free(s->histograms); free(s->doubles); free(s->indices); }
static char *save(const gf_hoeffding_forest *f, const gf_label *labels, size_t n, size_t *size) {
    char *out; size_t written; CHECK_OK(gf_hoeffding_forest_json_size(f,labels,n,size)); out = malloc(*size); CHECK(out);
    CHECK_OK(gf_hoeffding_forest_json_write(f,labels,n,out,*size,&written)); CHECK(written == *size); return out;
}
int main(void) {
    fixture f = fixture_open("tests/fixtures/online_trees.txt"); double *x = fixture_get(&f,"x",4*N), *y = fixture_get(&f,"y",N), *w = fixture_get(&f,"weights",N); size_t *cls = fixture_indices(&f,"classes",N), i, c;
    static const char *const names[] = {"tree_class","tree_value","tree_mean","tree_model"};
    for (c = 0; c < 4; ++c) {
        gf_hoeffding_config config; gf_hoeffding_storage s, s2; gf_hoeffding_tree t, copy; size_t k = c & 1 ? 1 : 3; double *want = fixture_get(&f,join(names[c],"predictions"),N/50*k), p[3], q[3];
        memset(&config,0,sizeof config); config.task = c & 1 ? GF_HOEFFDING_REGRESSION : GF_HOEFFDING_CLASSIFICATION; config.features = 4; config.classes = c & 1 ? 0 : 3; config.grace = 60; config.delta = 1e-3;
        if (c == 2) { config.leaf_mode = GF_HOEFFDING_MEAN; config.split_features = 2; config.seed = 9; }
        if (c == 3) { config.leaf_mode = GF_HOEFFDING_MODEL; config.max_leaves = 4; config.bins = 7; } else config.max_leaves = 100;
        CHECK_OK(gf_hoeffding_tree_requirements(&config,&s)); s2 = s; allocate(&s); allocate(&s2); CHECK_OK(gf_hoeffding_tree_init(&t,&config,&s)); CHECK_OK(gf_hoeffding_tree_init(&copy,&config,&s2));
        for (i = 0; i < N; ++i) {
            if (i%50 == 0) { CHECK_OK(gf_hoeffding_tree_predict(&t,x+4*i,4,p,k)); CHECK_ALL_NEAR(p,want+i/50*k,k,1e-9); }
            if (i == 1000) CHECK_OK(gf_hoeffding_tree_copy(&copy,&t));
            CHECK_OK(gf_hoeffding_tree_learn(&t,x+4*i,4,cls[i],y[i],w[i])); if (i >= 1000) CHECK_OK(gf_hoeffding_tree_learn(&copy,x+4*i,4,cls[i],y[i],w[i]));
        }
        want = fixture_get(&f,join(names[c],"shape"),2); CHECK((double)gf_hoeffding_tree_leaves(&t) == want[0] && (double)gf_hoeffding_tree_depth(&t) == want[1]);
        CHECK_OK(gf_hoeffding_tree_predict(&t,x,4,p,k)); CHECK_OK(gf_hoeffding_tree_predict(&copy,x,4,q,k)); for (i = 0; i < k; ++i) CHECK(p[i] == q[i]);
        release(&s); release(&s2);
    }
    for (c = 0; c < 2; ++c) {
        const char *name = c ? "forest_value" : "forest_class"; gf_hoeffding_forest_config config; gf_hoeffding_storage s; gf_hoeffding_forest forest; gf_hoeffding_member *members; size_t n, k = c ? 1 : 3; double *want = fixture_get(&f,join(name,"predictions"),(N/50+1)*k), p[3], scratch[3]; static const gf_label labels[3] = {{"a",1},{"b",1},{"c",1}}; char *saved = NULL; size_t saved_size = 0;
        memset(&config,0,sizeof config); config.tree.task = c ? GF_HOEFFDING_REGRESSION : GF_HOEFFDING_CLASSIFICATION; config.tree.features = 4; config.tree.classes = c ? 0 : 3; config.tree.grace = 50; config.tree.delta = 1e-3; config.tree.max_leaves = 40; config.trees = 5; config.seed = 4;
        CHECK_OK(gf_hoeffding_forest_requirements(&config,&n,&s)); allocate(&s); members = malloc(n*sizeof *members); CHECK(members); CHECK_OK(gf_hoeffding_forest_init(&forest,&config,members,n,&s));
        for (i = 0; i < N; ++i) {
            if (i == 2000) saved = save(&forest,labels,config.tree.classes,&saved_size);
            CHECK_OK(gf_hoeffding_forest_learn(&forest,x+4*i,4,cls[i],y[i],1,p,k,NULL)); if (i%50 == 0) CHECK_ALL_NEAR(p,want+i/50*k,k,1e-9); }
        CHECK_OK(gf_hoeffding_forest_predict(&forest,x,4,p,k,scratch,3)); CHECK_ALL_NEAR(p,want+N/50*k,k,1e-9);
        { /* a forest saved after 2000 samples learns on like the original */
            char text[16]; size_t nl; gf_label read[3]; gf_hoeffding_forest_config c2; gf_hoeffding_storage s2; gf_hoeffding_forest g; gf_hoeffding_member *m2; double q[3]; char *json = saved; size_t size = saved_size;
            CHECK_OK(gf_hoeffding_forest_json_config(json,size,&c2,&nl)); CHECK(nl == config.tree.classes); CHECK_OK(gf_hoeffding_forest_requirements(&c2,&n,&s2)); allocate(&s2); m2 = malloc(n*sizeof *m2); CHECK(m2);
            CHECK_OK(gf_hoeffding_forest_json_read(json,size,&g,m2,n,&s2,read,3,text,16)); if (nl) CHECK(read[2].length == 1 && read[2].data[0] == 'c');
            for (i = 2000; i < N; ++i) { CHECK_OK(gf_hoeffding_forest_learn(&g,x+4*i,4,cls[i],y[i],1,q,k,NULL)); if (i%50 == 0) CHECK_ALL_NEAR(q,want+i/50*k,k,1e-9); }
            for (i = 0; i < size; i += 1+size/300) CHECK(gf_hoeffding_forest_json_read(json,i,&g,m2,n,&s2,read,3,text,16) != GF_OK);
            free(json); free(m2); release(&s2);
        }
        want = fixture_get(&f,join(name,"shape"),2); CHECK((double)gf_hoeffding_forest_leaves(&forest) == want[0] && (double)forest.replaced == want[1]); printf("%s: %g replaced\n",name,want[1]);
        release(&s); free(members);
    }
    free(cls); fixture_close(&f); puts("online tree tests passed"); return 0;
}
