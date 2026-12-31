/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/encoder.h"
#include <string.h>
static int compare(gf_text_span a,gf_text_span b) {
    size_t n=a.length<b.length?a.length:b.length; int c=n?memcmp(a.data,b.data,n):0;
    if (c) return c;
    return a.length==b.length?0:(a.length<b.length?-1:1);
}
static int compare_entry(const gf_text_frequency *a,const gf_text_frequency *b,int rank) {
    if (rank && a->frequency!=b->frequency) return a->frequency>b->frequency?-1:1;
    return compare(a->value,b->value);
}
static void sift(gf_text_frequency *a,size_t root,size_t n,int rank) {
    while (root<n/2) {
        size_t child=root*2+1; gf_text_frequency tmp;
        if (child+1<n && compare_entry(a+child,a+child+1,rank)<0) ++child;
        if (compare_entry(a+root,a+child,rank)>=0) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(gf_text_frequency *a,size_t n,int rank) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n,rank);
    for (i=n;i>1;--i) { gf_text_frequency tmp=a[0]; a[0]=a[i-1]; a[i-1]=tmp; sift(a,0,i-1,rank); }
}
gf_status gf_text_select_frequent(const gf_text_span *documents,size_t count,size_t limit,
                                   gf_text_span *output,size_t output_count,gf_text_frequency *scratch,size_t scratch_count) {
    size_t i,n=0;
    if ((!documents && count) || !limit || (!output && count) || (!scratch && count)) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*scratch) || count>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    if (output_count<count || scratch_count<count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<count;++i) {
        if (!documents[i].data && documents[i].length) return GF_INVALID_ARGUMENT;
        scratch[i].value=documents[i]; scratch[i].frequency=1;
    }
    sort(scratch,count,0);
    for (i=0;i<count;++i) {
        if (n && !compare(scratch[i].value,scratch[n-1].value)) ++scratch[n-1].frequency;
        else { scratch[n]=scratch[i]; scratch[n].frequency=1; ++n; }
    }
    if (n>limit) {
        sort(scratch,n,1);
        sort(scratch,limit,0);
        for (i=0;i<count;++i) {
            size_t lo=0,hi=limit;
            while (lo<hi) {
                size_t mid=lo+(hi-lo)/2; int c=compare(scratch[mid].value,documents[i]);
                if (c<0) lo=mid+1; else hi=mid;
            }
            if (lo<limit && !compare(documents[i],scratch[lo].value)) output[i]=documents[i];
            else { output[i].data=""; output[i].length=0; }
        }
    } else for (i=0;i<count;++i) output[i]=documents[i];
    return GF_OK;
}
