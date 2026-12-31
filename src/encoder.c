/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/encoder.h"
#include <math.h>
#include <string.h>

static void sift(double *a, size_t root, size_t n) {
    while (root<n/2) {
        size_t child=2*root+1; double tmp;
        if (child+1<n && a[child]<a[child+1]) ++child;
        if (a[root]>=a[child]) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(double *a, size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) { double v=a[0]; a[0]=a[i-1]; a[i-1]=v; sift(a,0,i-1); }
}
gf_status gf_float_categories_fit(gf_float_categories *model, const double *data,
                                  size_t rows, size_t dims, size_t max_categories,
                                  size_t *offsets, size_t no, double *values, size_t nv) {
    size_t d,i,used=0; gf_float_categories result;
    if (!model || !data || !rows || !dims || !max_categories || !offsets || !values) return GF_INVALID_ARGUMENT;
    if (dims==SIZE_MAX || dims+1>SIZE_MAX/sizeof(size_t) || rows>SIZE_MAX/dims || rows*dims>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (no<dims+1) return GF_BUFFER_TOO_SMALL;
    for (d=0;d<dims;++d) {
        size_t unique=0;
        if (used>nv || rows>nv-used) return GF_BUFFER_TOO_SMALL;
        offsets[d]=used;
        for (i=0;i<rows;++i) {
            double x=data[i*dims+d]; if (!isfinite(x)) return GF_INVALID_ARGUMENT;
            values[used+i]=x;
        }
        sort(values+used,rows);
        for (i=0;i<rows;++i) if (!unique || values[used+i]!=values[used+unique-1])
            values[used+unique++]=values[used+i];
        if (unique>max_categories) return GF_OVERFLOW;
        used+=unique;
    }
    offsets[dims]=used; result.dimensions=dims; result.value_count=used;
    result.offsets=offsets; result.values=values; *model=result; return GF_OK;
}
gf_status gf_float_categories_encode(const gf_float_categories *m,
                                     const double *input, size_t ni, double *output, size_t no) {
    size_t d;
    if (!m || !m->offsets || !m->values || !m->dimensions || !input || !output) return GF_INVALID_ARGUMENT;
    if (ni!=m->dimensions || no!=m->value_count) return GF_DIMENSION_MISMATCH;
    if (no>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (d=0;d<ni;++d) if (!isfinite(input[d])) return GF_INVALID_ARGUMENT;
    memset(output,0,no*sizeof(*output));
    for (d=0;d<ni;++d) {
        size_t lo=m->offsets[d],hi=m->offsets[d+1],end=hi;
        while (lo<hi) { size_t mid=lo+(hi-lo)/2; if (m->values[mid]<input[d]) lo=mid+1; else hi=mid; }
        if (lo<end && m->values[lo]==input[d]) output[lo]=1;
    }
    return GF_OK;
}
static int ascii_alnum(unsigned char c) {
    return (c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9');
}
gf_status gf_hashing_encode_ascii(const char *text, size_t length, double *out, size_t dims) {
    size_t i=0;
    if (!text || !out || !dims) return GF_INVALID_ARGUMENT;
    if (dims>SIZE_MAX/sizeof(*out)) return GF_OVERFLOW;
    for (i=0;i<length;++i) if ((unsigned char)text[i]>=128) return GF_INVALID_ARGUMENT;
    memset(out,0,dims*sizeof(*out)); i=0;
    while (i<length) {
        uint64_t hash=UINT64_C(14695981039346656037);
        while (i<length && !ascii_alnum((unsigned char)text[i])) ++i;
        if (i==length) break;
        while (i<length && ascii_alnum((unsigned char)text[i])) {
            unsigned char c=(unsigned char)text[i++];
            if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
            hash^=c; hash*=UINT64_C(1099511628211);
        }
        out[hash%dims]+=(hash>>63) ? -1 : 1;
    }
    return GF_OK;
}

static unsigned char lower_ascii(unsigned char c) {
    return c>='A' && c<='Z' ? (unsigned char)(c-'A'+'a') : c;
}
static int term_compare(const gf_tfidf_term *a, const gf_tfidf_term *b, const char *text, int frequency) {
    size_t i,n=a->length<b->length ? a->length : b->length;
    if (frequency && a->document_frequency!=b->document_frequency)
        return a->document_frequency>b->document_frequency ? -1 : 1;
    for (i=0;i<n;++i) {
        unsigned char x=(unsigned char)text[a->offset+i],y=(unsigned char)text[b->offset+i];
        if (x!=y) return x<y ? -1 : 1;
    }
    return a->length==b->length ? 0 : (a->length<b->length ? -1 : 1);
}
static int query_compare(const char *query, size_t len, const gf_tfidf_term *term, const char *text) {
    size_t i,n=len<term->length ? len : term->length;
    for (i=0;i<n;++i) {
        unsigned char x=lower_ascii((unsigned char)query[i]),y=(unsigned char)text[term->offset+i];
        if (x!=y) return x<y ? -1 : 1;
    }
    return len==term->length ? 0 : (len<term->length ? -1 : 1);
}
static void term_sift(gf_tfidf_term *terms, size_t root, size_t n, const char *text, int frequency) {
    while (root<n/2) {
        size_t child=root*2+1; gf_tfidf_term tmp;
        if (child+1<n && term_compare(&terms[child],&terms[child+1],text,frequency)<0) ++child;
        if (term_compare(&terms[root],&terms[child],text,frequency)>=0) break;
        tmp=terms[root]; terms[root]=terms[child]; terms[child]=tmp; root=child;
    }
}
static void term_sort(gf_tfidf_term *terms, size_t n, const char *text, int frequency) {
    size_t i;
    for (i=n/2;i>0;--i) term_sift(terms,i-1,n,text,frequency);
    for (i=n;i>1;--i) {
        gf_tfidf_term tmp=terms[0]; terms[0]=terms[i-1]; terms[i-1]=tmp;
        term_sift(terms,0,i-1,text,frequency);
    }
}
gf_status gf_tfidf_fit_ascii(gf_tfidf *model, const gf_text_span *documents,
                             size_t count, size_t max_terms, gf_tfidf_term *terms,
                             size_t term_capacity, char *text, size_t text_capacity) {
    size_t d,pos,used=0,nterms=0,i; gf_tfidf result;
    if (!model || !documents || !count || !max_terms || !terms || !text) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || term_capacity>SIZE_MAX/sizeof(*terms)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        const char *s=documents[d].data; size_t len=documents[d].length;
        if (!s && len) return GF_INVALID_ARGUMENT;
        for (i=0;i<len;++i) if ((unsigned char)s[i]>=128) return GF_INVALID_ARGUMENT;
        pos=0;
        while (pos<len) {
            size_t begin;
            while (pos<len && !ascii_alnum((unsigned char)s[pos])) ++pos;
            begin=pos; while (pos<len && ascii_alnum((unsigned char)s[pos])) ++pos;
            if (begin==pos) continue;
            for (i=0;i<nterms;++i) if (!query_compare(s+begin,pos-begin,&terms[i],text)) break;
            if (i==nterms) {
                size_t k,word=pos-begin;
                if (nterms==term_capacity || used>text_capacity || word>text_capacity-used) return GF_BUFFER_TOO_SMALL;
                terms[i].offset=used; terms[i].length=word; terms[i].document_frequency=0; terms[i].last_document=0; terms[i].idf=0;
                for (k=0;k<word;++k) text[used+k]=(char)lower_ascii((unsigned char)s[begin+k]);
                used+=word; ++nterms;
            }
            if (terms[i].last_document!=d+1) { ++terms[i].document_frequency; terms[i].last_document=d+1; }
        }
    }
    term_sort(terms,nterms,text,1);
    if (nterms>max_terms) nterms=max_terms;
    term_sort(terms,nterms,text,0);
    for (i=0;i<nterms;++i) terms[i].idf=log((1+(double)count)/(1+(double)terms[i].document_frequency))+1;
    result.terms=terms; result.text=text; result.count=nterms; result.text_length=used; *model=result; return GF_OK;
}
gf_status gf_tfidf_encode_ascii(const gf_tfidf *model, const char *text, size_t len,
                                double *out, size_t output_count) {
    size_t i,pos=0; double norm=0;
    if (!model || (!text && len) || (model->count && (!model->terms || !model->text || !out))) return GF_INVALID_ARGUMENT;
    if (output_count!=model->count) return GF_DIMENSION_MISMATCH;
    if (output_count>SIZE_MAX/sizeof(*out)) return GF_OVERFLOW;
    for (i=0;i<len;++i) if ((unsigned char)text[i]>=128) return GF_INVALID_ARGUMENT;
    if (output_count) memset(out,0,output_count*sizeof(*out));
    while (pos<len) {
        size_t begin,lo=0,hi=model->count;
        while (pos<len && !ascii_alnum((unsigned char)text[pos])) ++pos;
        begin=pos; while (pos<len && ascii_alnum((unsigned char)text[pos])) ++pos;
        if (begin==pos) continue;
        while (lo<hi) {
            size_t mid=lo+(hi-lo)/2; int cmp=query_compare(text+begin,pos-begin,&model->terms[mid],model->text);
            if (cmp>0) lo=mid+1; else hi=mid;
        }
        if (lo<model->count && !query_compare(text+begin,pos-begin,&model->terms[lo],model->text)) out[lo]+=model->terms[lo].idf;
    }
    for (i=0;i<model->count;++i) norm+=out[i]*out[i];
    if (!isfinite(norm)) return GF_OVERFLOW;
    if (norm>0) { norm=sqrt(norm); for (i=0;i<model->count;++i) out[i]/=norm; }
    return GF_OK;
}

static gf_status normalize_ascii(const char *s, size_t len, char *out, size_t capacity, size_t *written) {
    size_t pos=0,n=0;
    while (pos<len) {
        size_t begin;
        while (pos<len && !ascii_alnum((unsigned char)s[pos])) ++pos;
        begin=pos; while (pos<len && ascii_alnum((unsigned char)s[pos])) ++pos;
        if (begin==pos) continue;
        if (n) { if (n==capacity) return GF_BUFFER_TOO_SMALL; out[n++]=' '; }
        while (begin<pos) { if (n==capacity) return GF_BUFFER_TOO_SMALL; out[n++]=(char)lower_ascii((unsigned char)s[begin++]); }
    }
    *written=n; return GF_OK;
}
static size_t dictionary_find(const gf_dictionary_entry *entries, size_t count,
                              const char *text, const char *word, size_t length) {
    size_t i;
    for (i=0;i<count;++i)
        if (entries[i].length==length && (!length || !memcmp(text+entries[i].offset,word,length))) break;
    return i;
}
gf_status gf_dictionary_fit_ascii(gf_dictionary *model, gf_dictionary_mode mode,
                                  const gf_text_span *documents, size_t count,
                                  gf_dictionary_entry *entries, size_t capacity,
                                  char *text, size_t text_capacity) {
    size_t d,i,used=0,nentries=0; gf_dictionary result;
    if (!model || !documents || !count || !entries || !text ||
        (mode!=GF_DICTIONARY_WHOLE && mode!=GF_DICTIONARY_TOKENS)) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || capacity>SIZE_MAX/sizeof(*entries)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        const char *s=documents[d].data; size_t len=documents[d].length,pos=0;
        if (!s && len) return GF_INVALID_ARGUMENT;
        for (i=0;i<len;++i) if ((unsigned char)s[i]>=128) return GF_INVALID_ARGUMENT;
        if (mode==GF_DICTIONARY_WHOLE) {
            size_t n; gf_status status=normalize_ascii(s,len,text+used,text_capacity-used,&n);
            if (status!=GF_OK) return status;
            if (dictionary_find(entries,nentries,text,text+used,n)==nentries) {
                if (nentries==capacity) return GF_BUFFER_TOO_SMALL;
                entries[nentries].offset=used; entries[nentries].length=n; ++nentries; used+=n;
            }
        } else while (pos<len) {
            size_t begin,n,k;
            while (pos<len && !ascii_alnum((unsigned char)s[pos])) ++pos;
            begin=pos; while (pos<len && ascii_alnum((unsigned char)s[pos])) ++pos;
            n=pos-begin; if (!n) continue;
            if (n>text_capacity-used) return GF_BUFFER_TOO_SMALL;
            for (k=0;k<n;++k) text[used+k]=(char)lower_ascii((unsigned char)s[begin+k]);
            if (dictionary_find(entries,nentries,text,text+used,n)==nentries) {
                if (nentries==capacity) return GF_BUFFER_TOO_SMALL;
                entries[nentries].offset=used; entries[nentries].length=n; ++nentries; used+=n;
            }
        }
    }
    result.mode=mode; result.entries=entries; result.text=text; result.count=nentries; result.text_length=used;
    *model=result; return GF_OK;
}
gf_status gf_dictionary_encode_ascii(const gf_dictionary *model, const char *text, size_t len,
                                     double *out, size_t output_count, char *scratch, size_t capacity) {
    size_t i,n,pos=0; gf_status status;
    if (!model || (!text && len) || !scratch || (model->count && (!model->entries || !model->text || !out)) ||
        (model->mode!=GF_DICTIONARY_WHOLE && model->mode!=GF_DICTIONARY_TOKENS)) return GF_INVALID_ARGUMENT;
    if (output_count!=model->count) return GF_DIMENSION_MISMATCH;
    if (output_count>SIZE_MAX/sizeof(*out)) return GF_OVERFLOW;
    for (i=0;i<len;++i) if ((unsigned char)text[i]>=128) return GF_INVALID_ARGUMENT;
    status=normalize_ascii(text,len,scratch,capacity,&n); if (status!=GF_OK) return status;
    if (output_count) memset(out,0,output_count*sizeof(*out));
    if (model->mode==GF_DICTIONARY_WHOLE) {
        i=dictionary_find(model->entries,model->count,model->text,scratch,n);
        if (i<model->count) out[i]=1;
    } else while (pos<n) {
        size_t begin=pos;
        while (pos<n && scratch[pos]!=' ') ++pos;
        i=dictionary_find(model->entries,model->count,model->text,scratch+begin,pos-begin);
        if (i<model->count) out[i]=1;
        if (pos<n) ++pos;
    }
    return GF_OK;
}

gf_status gf_ngrams_fit_ascii(gf_ngrams *model, const gf_text_span *documents,
                               size_t count, size_t gram_size, size_t max_grams,
                               double crop_ratio, gf_tfidf_term *grams, size_t capacity,
                               char *text, size_t text_capacity, char *scratch, size_t scratch_capacity) {
    size_t d,i,pos,n,used=0,ng=0; gf_ngrams result;
    if (!model || !documents || !count || !gram_size || !isfinite(crop_ratio) || crop_ratio<0 ||
        !grams || !text || !scratch) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || capacity>SIZE_MAX/sizeof(*grams)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        const char *s=documents[d].data; size_t len=documents[d].length; gf_status status;
        if (!s && len) return GF_INVALID_ARGUMENT;
        for (i=0;i<len;++i) if ((unsigned char)s[i]>=128) return GF_INVALID_ARGUMENT;
        status=normalize_ascii(s,len,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
        if (n<gram_size) continue;
        for (pos=0;pos<=n-gram_size;++pos) {
            for (i=0;i<ng;++i) if (!memcmp(text+grams[i].offset,scratch+pos,gram_size)) break;
            if (i==ng) {
                if (ng==capacity || used>text_capacity || gram_size>text_capacity-used) return GF_BUFFER_TOO_SMALL;
                grams[i].offset=used; grams[i].length=gram_size; grams[i].document_frequency=0; grams[i].last_document=0; grams[i].idf=0;
                memcpy(text+used,scratch+pos,gram_size); used+=gram_size; ++ng;
            }
            if (grams[i].last_document!=d+1) { ++grams[i].document_frequency; grams[i].last_document=d+1; }
        }
    }
    term_sort(grams,ng,text,1);
    if (max_grams && ng>max_grams) {
        size_t keep=0;
        while (keep<ng && (double)grams[keep].document_frequency>=crop_ratio*(double)count) ++keep;
        ng=keep<max_grams ? keep : max_grams;
    }
    result.grams=grams; result.text=text; result.count=ng; result.text_length=used; result.gram_size=gram_size;
    *model=result; return GF_OK;
}
gf_status gf_ngrams_encode_ascii(const gf_ngrams *model, const char *text, size_t len,
                                  double *out, size_t output_count, char *scratch, size_t scratch_capacity) {
    size_t i,pos,n; gf_status status;
    if (!model || !model->gram_size || (!text && len) || !scratch ||
        (model->count && (!model->grams || !model->text || !out))) return GF_INVALID_ARGUMENT;
    if (output_count!=model->count) return GF_DIMENSION_MISMATCH;
    if (output_count>SIZE_MAX/sizeof(*out)) return GF_OVERFLOW;
    for (i=0;i<len;++i) if ((unsigned char)text[i]>=128) return GF_INVALID_ARGUMENT;
    status=normalize_ascii(text,len,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
    if (output_count) memset(out,0,output_count*sizeof(*out));
    if (n<model->gram_size) return GF_OK;
    for (pos=0;pos<=n-model->gram_size;++pos)
        for (i=0;i<model->count;++i)
            if (!memcmp(model->text+model->grams[i].offset,scratch+pos,model->gram_size)) { out[i]=1; break; }
    return GF_OK;
}

static int rank_later(const double *data,size_t dimensions,size_t column,size_t a,size_t b) {
    double x=data[a*dimensions+column],y=data[b*dimensions+column];
    return x>y || (x==y && a>b);
}
static void rank_sift(size_t *order,size_t root,size_t n,const double *data,size_t dimensions,size_t column) {
    while (root<n/2) {
        size_t child=2*root+1,tmp;
        if (child+1<n && rank_later(data,dimensions,column,order[child+1],order[child])) ++child;
        if (!rank_later(data,dimensions,column,order[child],order[root])) return;
        tmp=order[root]; order[root]=order[child]; order[child]=tmp; root=child;
    }
}
static void rank_column(const double *data,size_t rows,size_t dimensions,size_t column,double *ranks,size_t *order) {
    size_t i,j,k;
    for (i=0;i<rows;++i) order[i]=i;
    for (i=rows/2;i>0;--i) rank_sift(order,i-1,rows,data,dimensions,column);
    for (i=rows;i>1;--i) {
        size_t tmp=order[0]; order[0]=order[i-1]; order[i-1]=tmp;
        rank_sift(order,0,i-1,data,dimensions,column);
    }
    for (i=0;i<rows;i=j) {
        double rank; j=i+1;
        while (j<rows && data[order[j]*dimensions+column]==data[order[i]*dimensions+column]) ++j;
        rank=((double)i+(double)(j-1))/2+1;
        for (k=i;k<j;++k) ranks[order[k]]=rank;
    }
}
gf_status gf_float_reducer_fit(gf_float_reducer *model,const double *data,size_t rows,size_t dimensions,
                                double threshold,unsigned char *keep,size_t nk,double *ranks,size_t nr,
                                size_t *order,size_t no) {
    size_t i,j,k,outputs=0; gf_float_reducer result;
    if (!model || !data || !rows || !dimensions || !isfinite(threshold) || threshold<0 || threshold>1 ||
        !keep || !ranks || !order) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/dimensions || rows*dimensions>SIZE_MAX/sizeof(double) ||
        rows>SIZE_MAX/sizeof(size_t)) return GF_OVERFLOW;
    if (nk<dimensions || nr<rows*dimensions || no<rows) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows*dimensions;++i) if (!isfinite(data[i])) return GF_INVALID_ARGUMENT;
    memset(keep,0,dimensions);
    for (i=0;i<dimensions;++i) {
        int constant=1,redundant=0; double center=((double)rows+1)/2;
        for (j=1;j<rows;++j) if (data[j*dimensions+i]!=data[i]) { constant=0; break; }
        if (constant) continue;
        rank_column(data,rows,dimensions,i,ranks+i*rows,order);
        for (j=0;j<i;++j) if (keep[j]) {
            double xy=0,xx=0,yy=0;
            for (k=0;k<rows;++k) {
                double x=ranks[i*rows+k]-center,y=ranks[j*rows+k]-center;
                xy+=x*y; xx+=x*x; yy+=y*y;
            }
            if (!isfinite(xy) || !isfinite(xx) || !isfinite(yy)) return GF_OVERFLOW;
            if (xx>0 && yy>0 && fabs((xy/sqrt(xx))/sqrt(yy))>=threshold) { redundant=1; break; }
        }
        if (!redundant) { keep[i]=1; ++outputs; }
    }
    result.inputs=dimensions; result.outputs=outputs; result.keep=keep; *model=result; return GF_OK;
}
gf_status gf_float_reducer_encode(const gf_float_reducer *model,const double *input,size_t ni,
                                   double *output,size_t no) {
    size_t i,n=0;
    if (!model || !model->inputs || !model->keep || !input || (model->outputs && !output)) return GF_INVALID_ARGUMENT;
    if (ni!=model->inputs || no!=model->outputs) return GF_DIMENSION_MISMATCH;
    for (i=0;i<ni;++i) {
        if (model->keep[i]>1 || !isfinite(input[i])) return GF_INVALID_ARGUMENT;
        if (model->keep[i]) { if (n==no) return GF_INVALID_ARGUMENT; output[n++]=input[i]; }
    }
    return n==no?GF_OK:GF_INVALID_ARGUMENT;
}
