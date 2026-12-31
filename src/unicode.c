/* SPDX-License-Identifier: Apache-2.0 */
/* Unicode tables are generated from Go's Unicode package; see licenses/go-unicode.txt. */
#include "gofast/encoder.h"
#include <math.h>
#include <string.h>
struct unicode_range { uint32_t first,last; };
struct unicode_case { uint32_t first,last; int32_t delta; };
#include "unicode_tables.h"

static uint32_t lower(uint32_t cp) {
    size_t lo=0,hi=sizeof(unicode_lower)/sizeof(unicode_lower[0]);
    while (lo<hi) {
        size_t mid=lo+(hi-lo)/2;
        if (unicode_lower[mid].last<cp) lo=mid+1; else hi=mid;
    }
    if (lo<sizeof(unicode_lower)/sizeof(unicode_lower[0]) && unicode_lower[lo].first<=cp)
        return (uint32_t)((int64_t)cp+unicode_lower[lo].delta);
    return cp;
}
static int alnum(uint32_t cp) {
    size_t lo=0,hi=sizeof(unicode_alnum)/sizeof(unicode_alnum[0]);
    while (lo<hi) {
        size_t mid=lo+(hi-lo)/2;
        if (unicode_alnum[mid].last<cp) lo=mid+1; else hi=mid;
    }
    return lo<sizeof(unicode_alnum)/sizeof(unicode_alnum[0]) && unicode_alnum[lo].first<=cp;
}
static uint32_t next(const unsigned char *text,size_t length,size_t *position) {
    size_t pos=*position,i,extra; unsigned char c=text[pos]; uint32_t cp;
    if (c<0x80) { *position=pos+1; return c; }
    if (c>=0xc2 && c<=0xdf) { cp=c&31; extra=1; }
    else if (c>=0xe0 && c<=0xef) { cp=c&15; extra=2; }
    else if (c>=0xf0 && c<=0xf4) { cp=c&7; extra=3; }
    else { *position=pos+1; return 0xfffd; }
    if (extra>=length-pos) { *position=pos+1; return 0xfffd; }
    for (i=1;i<=extra;++i) {
        unsigned char byte=text[pos+i];
        if ((byte&0xc0)!=0x80) { *position=pos+1; return 0xfffd; }
        cp=(cp<<6)|(byte&63);
    }
    if ((extra==1 && cp<0x80) || (extra==2 && cp<0x800) || (extra==3 && cp<0x10000) ||
        cp>0x10ffff || (cp>=0xd800 && cp<=0xdfff)) { *position=pos+1; return 0xfffd; }
    *position=pos+extra+1; return cp;
}
static size_t encode(uint32_t cp,unsigned char out[4]) {
    if (cp<0x80) { out[0]=(unsigned char)cp; return 1; }
    if (cp<0x800) { out[0]=(unsigned char)(0xc0|(cp>>6)); out[1]=(unsigned char)(0x80|(cp&63)); return 2; }
    if (cp<0x10000) {
        out[0]=(unsigned char)(0xe0|(cp>>12)); out[1]=(unsigned char)(0x80|((cp>>6)&63)); out[2]=(unsigned char)(0x80|(cp&63)); return 3;
    }
    out[0]=(unsigned char)(0xf0|(cp>>18)); out[1]=(unsigned char)(0x80|((cp>>12)&63));
    out[2]=(unsigned char)(0x80|((cp>>6)&63)); out[3]=(unsigned char)(0x80|(cp&63)); return 4;
}
gf_status gf_normalize_utf8(const char *text,size_t length,char *output,size_t capacity,size_t *written) {
    size_t pos=0,used=0; int any=0,in_token=0;
    if ((!text && length) || !output || !written) return GF_INVALID_ARGUMENT;
    while (pos<length) {
        uint32_t cp=lower(next((const unsigned char *)text,length,&pos));
        if (alnum(cp)) {
            unsigned char bytes[4]; size_t n=encode(cp,bytes),extra=(!in_token && any)?1:0;
            if (used>capacity || extra>capacity-used || n>capacity-used-extra) return GF_BUFFER_TOO_SMALL;
            if (extra) output[used++]=' ';
            memcpy(output+used,bytes,n); used+=n; in_token=1; any=1;
        } else in_token=0;
    }
    *written=used; return GF_OK;
}
gf_status gf_hashing_encode_utf8(const char *text,size_t length,double *output,size_t dimensions) {
    size_t pos=0; int in_token=0; uint64_t hash=UINT64_C(14695981039346656037);
    if ((!text && length) || !output || !dimensions) return GF_INVALID_ARGUMENT;
    if (dimensions>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    memset(output,0,dimensions*sizeof(*output));
    while (pos<length) {
        uint32_t cp=lower(next((const unsigned char *)text,length,&pos));
        if (alnum(cp)) {
            unsigned char bytes[4]; size_t i,n=encode(cp,bytes);
            for (i=0;i<n;++i) { hash^=bytes[i]; hash*=UINT64_C(1099511628211); }
            in_token=1;
        } else if (in_token) {
            output[hash%dimensions]+=(hash>>63)?-1:1;
            hash=UINT64_C(14695981039346656037); in_token=0;
        }
    }
    if (in_token) output[hash%dimensions]+=(hash>>63)?-1:1;
    return GF_OK;
}

static size_t dict_find(const gf_dictionary_entry *entries,size_t count,const char *storage,const char *text,size_t length) {
    size_t i;
    for (i=0;i<count;++i) if (entries[i].length==length && (!length || !memcmp(storage+entries[i].offset,text,length))) break;
    return i;
}
gf_status gf_dictionary_fit_utf8(gf_dictionary *model,gf_dictionary_mode mode,const gf_text_span *documents,
                                  size_t count,gf_dictionary_entry *entries,size_t entry_capacity,
                                  char *storage,size_t storage_capacity,char *scratch,size_t scratch_capacity) {
    size_t d,used=0,nentries=0; gf_dictionary result;
    if (!model || !documents || !count || !entries || !storage || !scratch ||
        (mode!=GF_DICTIONARY_WHOLE && mode!=GF_DICTIONARY_TOKENS)) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || entry_capacity>SIZE_MAX/sizeof(*entries)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        size_t length,pos=0; gf_status status=gf_normalize_utf8(documents[d].data,documents[d].length,scratch,scratch_capacity,&length);
        if (status!=GF_OK) return status;
        do {
            size_t begin=pos,n,index;
            if (mode==GF_DICTIONARY_WHOLE) pos=length;
            else { while (pos<length && scratch[pos]!=' ') ++pos; }
            n=pos-begin;
            if (mode==GF_DICTIONARY_WHOLE || n) {
                index=dict_find(entries,nentries,storage,scratch+begin,n);
                if (index==nentries) {
                    if (nentries==entry_capacity || used>storage_capacity || n>storage_capacity-used) return GF_BUFFER_TOO_SMALL;
                    if (n) memcpy(storage+used,scratch+begin,n);
                    entries[nentries].offset=used; entries[nentries].length=n; ++nentries; used+=n;
                }
            }
            if (pos<length) ++pos;
        } while (mode==GF_DICTIONARY_TOKENS && pos<length);
    }
    result.mode=mode; result.entries=entries; result.text=storage; result.count=nentries; result.text_length=used;
    *model=result; return GF_OK;
}
gf_status gf_dictionary_encode_utf8(const gf_dictionary *model,const char *text,size_t length,
                                     double *output,size_t count,char *scratch,size_t scratch_capacity) {
    size_t n,pos=0,index; gf_status status;
    if (!model || (!text && length) || !scratch || (model->count && (!model->entries || !model->text || !output)) ||
        (model->mode!=GF_DICTIONARY_WHOLE && model->mode!=GF_DICTIONARY_TOKENS)) return GF_INVALID_ARGUMENT;
    if (count!=model->count) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    status=gf_normalize_utf8(text,length,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
    if (count) memset(output,0,count*sizeof(double));
    if (model->mode==GF_DICTIONARY_WHOLE) {
        index=dict_find(model->entries,model->count,model->text,scratch,n);
        if (index<model->count) output[index]=1;
    } else while (pos<n) {
        size_t begin=pos;
        while (pos<n && scratch[pos]!=' ') ++pos;
        index=dict_find(model->entries,model->count,model->text,scratch+begin,pos-begin);
        if (index<model->count) output[index]=1;
        if (pos<n) ++pos;
    }
    return GF_OK;
}

static int compare_bytes(const char *a,size_t na,const char *b,size_t nb) {
    size_t n=na<nb?na:nb; int cmp=n?memcmp(a,b,n):0;
    return cmp?cmp:(na==nb?0:(na<nb?-1:1));
}
static int term_compare(const gf_tfidf_term *a,const gf_tfidf_term *b,const char *storage,int frequency) {
    if (frequency && a->document_frequency!=b->document_frequency)
        return a->document_frequency>b->document_frequency?-1:1;
    return compare_bytes(storage+a->offset,a->length,storage+b->offset,b->length);
}
static void term_sift(gf_tfidf_term *terms,size_t root,size_t n,const char *storage,int frequency) {
    while (root<n/2) {
        size_t child=2*root+1; gf_tfidf_term tmp;
        if (child+1<n && term_compare(&terms[child],&terms[child+1],storage,frequency)<0) ++child;
        if (term_compare(&terms[root],&terms[child],storage,frequency)>=0) break;
        tmp=terms[root]; terms[root]=terms[child]; terms[child]=tmp; root=child;
    }
}
static void term_sort(gf_tfidf_term *terms,size_t n,const char *storage,int frequency) {
    size_t i;
    for (i=n/2;i>0;--i) term_sift(terms,i-1,n,storage,frequency);
    for (i=n;i>1;--i) {
        gf_tfidf_term tmp=terms[0]; terms[0]=terms[i-1]; terms[i-1]=tmp;
        term_sift(terms,0,i-1,storage,frequency);
    }
}
static size_t term_find(const gf_tfidf_term *terms,size_t count,const char *storage,const char *text,size_t length) {
    size_t i;
    for (i=0;i<count;++i)
        if (!compare_bytes(storage+terms[i].offset,terms[i].length,text,length)) break;
    return i;
}
gf_status gf_tfidf_fit_utf8(gf_tfidf *model,const gf_text_span *documents,size_t count,size_t max_terms,
                             gf_tfidf_term *terms,size_t capacity,char *storage,size_t storage_capacity,
                             char *scratch,size_t scratch_capacity) {
    size_t d,used=0,nterms=0,i; gf_tfidf result;
    if (!model || !documents || !count || !max_terms || !terms || !storage || !scratch) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || capacity>SIZE_MAX/sizeof(*terms)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        size_t length,pos=0; gf_status status=gf_normalize_utf8(documents[d].data,documents[d].length,scratch,scratch_capacity,&length);
        if (status!=GF_OK) return status;
        while (pos<length) {
            size_t begin=pos,n,index;
            while (pos<length && scratch[pos]!=' ') ++pos;
            n=pos-begin; index=term_find(terms,nterms,storage,scratch+begin,n);
            if (index==nterms) {
                if (nterms==capacity || used>storage_capacity || n>storage_capacity-used) return GF_BUFFER_TOO_SMALL;
                terms[index].offset=used; terms[index].length=n; terms[index].document_frequency=0;
                terms[index].last_document=0; terms[index].idf=0;
                memcpy(storage+used,scratch+begin,n); used+=n; ++nterms;
            }
            if (terms[index].last_document!=d+1) { ++terms[index].document_frequency; terms[index].last_document=d+1; }
            if (pos<length) ++pos;
        }
    }
    term_sort(terms,nterms,storage,1); if (nterms>max_terms) nterms=max_terms;
    term_sort(terms,nterms,storage,0);
    for (i=0;i<nterms;++i) terms[i].idf=log((1+(double)count)/(1+(double)terms[i].document_frequency))+1;
    result.terms=terms; result.text=storage; result.count=nterms; result.text_length=used; *model=result;
    return GF_OK;
}
gf_status gf_tfidf_encode_utf8(const gf_tfidf *model,const char *text,size_t length,double *output,size_t count,
                                char *scratch,size_t scratch_capacity) {
    size_t n,pos=0,i; double norm=0; gf_status status;
    if (!model || (!text && length) || !scratch || (model->count && (!model->terms || !model->text || !output)))
        return GF_INVALID_ARGUMENT;
    if (count!=model->count) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    status=gf_normalize_utf8(text,length,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
    if (count) memset(output,0,count*sizeof(*output));
    while (pos<n) {
        size_t begin=pos,lo=0,hi=model->count;
        while (pos<n && scratch[pos]!=' ') ++pos;
        while (lo<hi) {
            size_t mid=lo+(hi-lo)/2; const gf_tfidf_term *term=&model->terms[mid];
            int cmp=compare_bytes(scratch+begin,pos-begin,model->text+term->offset,term->length);
            if (cmp>0) lo=mid+1; else hi=mid;
        }
        if (lo<model->count) {
            const gf_tfidf_term *term=&model->terms[lo];
            if (!compare_bytes(scratch+begin,pos-begin,model->text+term->offset,term->length)) output[lo]+=term->idf;
        }
        if (pos<n) ++pos;
    }
    for (i=0;i<count;++i) norm+=output[i]*output[i];
    if (!isfinite(norm)) return GF_OVERFLOW;
    if (norm>0) { norm=sqrt(norm); for (i=0;i<count;++i) output[i]/=norm; }
    return GF_OK;
}

gf_status gf_ngrams_fit_utf8(gf_ngrams *model,const gf_text_span *documents,size_t count,size_t gram_size,
                              size_t max_grams,double crop_ratio,gf_tfidf_term *grams,size_t capacity,
                              char *storage,size_t storage_capacity,char *scratch,size_t scratch_capacity) {
    size_t d,used=0,ng=0; gf_ngrams result;
    if (!model || !documents || !count || !gram_size || !isfinite(crop_ratio) || crop_ratio<0 ||
        !grams || !storage || !scratch) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || capacity>SIZE_MAX/sizeof(*grams)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        size_t length,pos=0; gf_status status=gf_normalize_utf8(documents[d].data,documents[d].length,scratch,scratch_capacity,&length);
        if (status!=GF_OK) return status;
        while (pos<length) {
            size_t end=pos,i,index;
            for (i=0;i<gram_size && end<length;++i) (void)next((const unsigned char *)scratch,length,&end);
            if (i<gram_size) break;
            index=term_find(grams,ng,storage,scratch+pos,end-pos);
            if (index==ng) {
                size_t bytes=end-pos;
                if (ng==capacity || used>storage_capacity || bytes>storage_capacity-used) return GF_BUFFER_TOO_SMALL;
                grams[index].offset=used; grams[index].length=bytes; grams[index].document_frequency=0;
                grams[index].last_document=0; grams[index].idf=0;
                memcpy(storage+used,scratch+pos,bytes); used+=bytes; ++ng;
            }
            if (grams[index].last_document!=d+1) { ++grams[index].document_frequency; grams[index].last_document=d+1; }
            (void)next((const unsigned char *)scratch,length,&pos);
        }
    }
    term_sort(grams,ng,storage,1);
    if (max_grams && ng>max_grams) {
        size_t keep=0;
        while (keep<ng && (double)grams[keep].document_frequency>=crop_ratio*(double)count) ++keep;
        ng=keep<max_grams?keep:max_grams;
    }
    result.grams=grams; result.text=storage; result.count=ng; result.text_length=used; result.gram_size=gram_size;
    *model=result; return GF_OK;
}
gf_status gf_ngrams_encode_utf8(const gf_ngrams *model,const char *text,size_t length,double *output,size_t count,
                                 char *scratch,size_t scratch_capacity) {
    size_t n,pos=0; gf_status status;
    if (!model || !model->gram_size || (!text && length) || !scratch ||
        (model->count && (!model->grams || !model->text || !output))) return GF_INVALID_ARGUMENT;
    if (count!=model->count) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    status=gf_normalize_utf8(text,length,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
    if (count) memset(output,0,count*sizeof(*output));
    while (pos<n) {
        size_t end=pos,i,index;
        for (i=0;i<model->gram_size && end<n;++i) (void)next((const unsigned char *)scratch,n,&end);
        if (i<model->gram_size) break;
        index=term_find(model->grams,model->count,model->text,scratch+pos,end-pos);
        if (index<model->count) output[index]=1;
        (void)next((const unsigned char *)scratch,n,&pos);
    }
    return GF_OK;
}

gf_status gf_tags_fit_utf8(gf_tags *model,const gf_text_span *documents,size_t count,
                           gf_dictionary_entry *entries,size_t entry_capacity,
                           char *storage,size_t storage_capacity,char *scratch,size_t scratch_capacity) {
    static const char separators[]={';','|',','};
    size_t i,d,frequency[3]={0,0,0},best=0,used=0,nentries=0; gf_tags result;
    if (!model || !documents || !count || !entries || !storage || !scratch) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents) || entry_capacity>SIZE_MAX/sizeof(*entries)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        if (!documents[d].data && documents[d].length) return GF_INVALID_ARGUMENT;
        for (i=0;i<3;++i) if (documents[d].length && memchr(documents[d].data,separators[i],documents[d].length)) ++frequency[i];
    }
    for (i=1;i<3;++i) if (frequency[i]>frequency[best]) best=i;
    result.separator=separators[best];
    for (d=0;d<count;++d) {
        const char *input=documents[d].data?documents[d].data:""; size_t length=documents[d].length,pos=0;
        do {
            size_t begin=pos,n,index; gf_status status;
            while (pos<length && input[pos]!=result.separator) ++pos;
            status=gf_normalize_utf8(input+begin,pos-begin,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
            if (n) {
                index=dict_find(entries,nentries,storage,scratch,n);
                if (index==nentries) {
                    if (nentries==entry_capacity || used>storage_capacity || n>storage_capacity-used) return GF_BUFFER_TOO_SMALL;
                    memcpy(storage+used,scratch,n); entries[nentries].offset=used; entries[nentries].length=n;
                    used+=n; ++nentries;
                }
            }
            if (pos<length) ++pos; else break;
        } while (1);
    }
    result.dictionary.mode=GF_DICTIONARY_WHOLE; result.dictionary.entries=entries;
    result.dictionary.text=storage; result.dictionary.count=nentries; result.dictionary.text_length=used;
    *model=result; return GF_OK;
}
gf_status gf_tags_encode_utf8(const gf_tags *model,const char *text,size_t length,
                               double *output,size_t count,char *scratch,size_t scratch_capacity) {
    size_t pos=0; gf_status status; const gf_dictionary *dict;
    if (!model || (!text && length) || !scratch ||
        (model->separator!=';' && model->separator!='|' && model->separator!=',')) return GF_INVALID_ARGUMENT;
    dict=&model->dictionary;
    if (count!=dict->count) return GF_DIMENSION_MISMATCH;
    if (count>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    if (count && (!output || !dict->entries || !dict->text)) return GF_INVALID_ARGUMENT;
    if (!text) text="";
    if (count) memset(output,0,count*sizeof(*output));
    do {
        size_t begin=pos,n,index;
        while (pos<length && text[pos]!=model->separator) ++pos;
        status=gf_normalize_utf8(text+begin,pos-begin,scratch,scratch_capacity,&n); if (status!=GF_OK) return status;
        if (n) {
            index=dict_find(dict->entries,dict->count,dict->text,scratch,n);
            if (index<dict->count) output[index]=1;
        }
        if (pos<length) ++pos; else break;
    } while (1);
    return GF_OK;
}

static int unicode_space(uint32_t cp) {
    return (cp>=9 && cp<=13) || cp==0x20 || cp==0x85 || cp==0xa0 || cp==0x1680 ||
           (cp>=0x2000 && cp<=0x200a) || cp==0x2028 || cp==0x2029 || cp==0x202f ||
           cp==0x205f || cp==0x3000;
}
gf_status gf_text_is_missing_utf8(const char *text,size_t length,int *missing) {
    static const char *const tokens[]={"na","n/a","nan","null","none","?"};
    size_t pos=0,begin=length,end=0,i,j;
    if ((!text && length) || !missing) return GF_INVALID_ARGUMENT;
    while (pos<length) {
        size_t start=pos; uint32_t cp=next((const unsigned char *)text,length,&pos);
        if (!unicode_space(cp)) { if (begin==length) begin=start; end=pos; }
    }
    if (begin==length) { *missing=1; return GF_OK; }
    for (i=0;i<sizeof(tokens)/sizeof(tokens[0]);++i) {
        size_t n=strlen(tokens[i]);
        if (end-begin!=n) continue;
        for (j=0;j<n;++j) {
            unsigned char c=(unsigned char)text[begin+j];
            if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
            if (c!=(unsigned char)tokens[i][j]) break;
        }
        if (j==n) { *missing=1; return GF_OK; }
    }
    *missing=0; return GF_OK;
}
gf_status gf_text_parse_boolean_utf8(const char *text,size_t length,int *value) {
    static const char *const true_words[]={"true","yes","y","t","ja","j","on","wahr"};
    static const char *const false_words[]={"false","no","n","f","nein","off","falsch"};
    size_t pos=0,begin=length,end=0,kind,i,j;
    if ((!text && length) || !value) return GF_INVALID_ARGUMENT;
    while (pos<length) {
        size_t start=pos; uint32_t cp=next((const unsigned char *)text,length,&pos);
        if (!unicode_space(cp)) { if (begin==length) begin=start; end=pos; }
    }
    if (begin==length) return GF_INVALID_FORMAT;
    for (kind=0;kind<2;++kind) {
        const char *const *words=kind?false_words:true_words;
        size_t count=kind?sizeof(false_words)/sizeof(false_words[0]):sizeof(true_words)/sizeof(true_words[0]);
        for (i=0;i<count;++i) {
            size_t n=strlen(words[i]); if (end-begin!=n) continue;
            for (j=0;j<n;++j) {
                unsigned char c=(unsigned char)text[begin+j];
                if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
                if (c!=(unsigned char)words[i][j]) break;
            }
            if (j==n) { *value=kind?0:1; return GF_OK; }
        }
    }
    return GF_INVALID_FORMAT;
}
static int blank_text(const char *text,size_t length) {
    size_t pos=0;
    while (pos<length) if (!unicode_space(next((const unsigned char *)text,length,&pos))) return 0;
    return 1;
}
static gf_status scan_storage_check(gf_text_scan_storage *s) {
    if (!s || !s->entries || !s->text || !s->scratch || !s->combination) return GF_INVALID_ARGUMENT;
    if (s->entry_capacity>SIZE_MAX/sizeof(*s->entries)) return GF_OVERFLOW;
    return GF_OK;
}
static gf_status scan_intern(gf_text_scan_storage *s,size_t *entries,size_t *used,
                              unsigned char kind,const char *text,size_t length,int *added) {
    size_t i;
    if (length==SIZE_MAX) return GF_OVERFLOW;
    for (i=0;i<*entries;++i) {
        size_t offset=s->entries[i].offset;
        if (s->entries[i].length==length+1 && (unsigned char)s->text[offset]==kind &&
            (!length || !memcmp(s->text+offset+1,text,length))) { *added=0; return GF_OK; }
    }
    if (*entries==s->entry_capacity || *used>s->text_capacity || length+1>s->text_capacity-*used)
        return GF_BUFFER_TOO_SMALL;
    s->entries[*entries].offset=*used; s->entries[*entries].length=length+1; ++*entries;
    s->text[(*used)++]=(char)kind;
    if (length) memcpy(s->text+*used,text,length);
    *used+=length; *added=1; return GF_OK;
}
gf_status gf_text_scan_config_default(gf_text_scan_config *config) {
    if (!config) return GF_INVALID_ARGUMENT;
    config->dictionary_max_entries=50; config->dictionary_max_tokens=5;
    config->split_dictionary_max_entries=100; config->ngram_max_length=20;
    config->default_type=GF_TEXT_NGRAMS; return GF_OK;
}
gf_status gf_tags_look_like_utf8(const gf_text_span *documents,size_t count,gf_text_scan_storage *s,int *result) {
    static const char separators[]={';','|',','};
    size_t d,i,nonblank=0,frequency[3]={0,0,0},best=0,entries=0,used=0,unique_tags=0,unique_combinations=0;
    gf_status status=scan_storage_check(s);
    if (status!=GF_OK) return status;
    if (!documents || !result) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*documents)) return GF_OVERFLOW;
    for (d=0;d<count;++d) {
        const char *text=documents[d].data; size_t length=documents[d].length;
        if (!text && length) return GF_INVALID_ARGUMENT;
        if (blank_text(text,length)) continue;
        ++nonblank;
        for (i=0;i<3;++i) if (memchr(text,separators[i],length)) ++frequency[i];
    }
    for (i=1;i<3;++i) if (frequency[i]>frequency[best]) best=i;
    if (!frequency[best] || frequency[best]<2 || frequency[best]<nonblank/10+(nonblank%10!=0)) {
        *result=0; return GF_OK;
    }
    for (d=0;d<count;++d) {
        const char *text=documents[d].data; size_t length=documents[d].length,pos=0,combo=0; int first=1,added;
        if (blank_text(text,length)) continue;
        do {
            size_t begin=pos,n,chars=0,words=0,at=0;
            while (pos<length && text[pos]!=separators[best]) ++pos;
            status=gf_normalize_utf8(text+begin,pos-begin,s->scratch,s->scratch_capacity,&n);
            if (status!=GF_OK) return status;
            if (n) {
                words=1;
                while (at<n) { if (s->scratch[at]==' ') ++words; (void)next((const unsigned char *)s->scratch,n,&at); ++chars; }
                if (words>3 || chars>40) { *result=0; return GF_OK; }
                status=scan_intern(s,&entries,&used,0,s->scratch,n,&added); if (status!=GF_OK) return status;
                if (added) ++unique_tags;
                if (combo>s->combination_capacity || (!first && combo==s->combination_capacity)) return GF_BUFFER_TOO_SMALL;
                if (!first) s->combination[combo++]=separators[best];
                if (n>s->combination_capacity-combo) return GF_BUFFER_TOO_SMALL;
                memcpy(s->combination+combo,s->scratch,n); combo+=n; first=0;
            }
            if (pos<length) ++pos; else break;
        } while (1);
        status=scan_intern(s,&entries,&used,1,s->combination,combo,&added); if (status!=GF_OK) return status;
        if (added) ++unique_combinations;
    }
    *result=unique_tags<unique_combinations; return GF_OK;
}
gf_status gf_text_choose_utf8(const gf_text_span *documents,size_t count,const gf_text_scan_config *config,
                              gf_text_scan_storage *s,gf_text_encoder_type *result) {
    size_t i,max_tokens=0,max_length=0; gf_dictionary dict; int tags; gf_status status;
    if (!documents || !count || !config || !result || config->default_type<GF_TEXT_DICTIONARY ||
        config->default_type>GF_TEXT_TAGS) return GF_INVALID_ARGUMENT;
    status=scan_storage_check(s); if (status!=GF_OK) return status;
    status=gf_tags_look_like_utf8(documents,count,s,&tags); if (status!=GF_OK) return status;
    if (tags) { *result=GF_TEXT_TAGS; return GF_OK; }
    status=gf_dictionary_fit_utf8(&dict,GF_DICTIONARY_WHOLE,documents,count,s->entries,s->entry_capacity,
                                   s->text,s->text_capacity,s->scratch,s->scratch_capacity);
    if (status!=GF_OK) return status;
    for (i=0;i<count;++i) {
        size_t n,pos=0,tokens=0,characters=0;
        status=gf_normalize_utf8(documents[i].data,documents[i].length,s->scratch,s->scratch_capacity,&n);
        if (status!=GF_OK) return status;
        if (n) tokens=1;
        while (pos<n) { if (s->scratch[pos]==' ') ++tokens; (void)next((const unsigned char *)s->scratch,n,&pos); ++characters; }
        if (tokens>max_tokens) max_tokens=tokens;
        if (characters>max_length) max_length=characters;
    }
    if (dict.count<=config->dictionary_max_entries && max_tokens<=config->dictionary_max_tokens) {
        *result=GF_TEXT_DICTIONARY; return GF_OK;
    }
    status=gf_dictionary_fit_utf8(&dict,GF_DICTIONARY_TOKENS,documents,count,s->entries,s->entry_capacity,
                                   s->text,s->text_capacity,s->scratch,s->scratch_capacity);
    if (status!=GF_OK) return status;
    if (dict.count<config->split_dictionary_max_entries) *result=GF_TEXT_SPLIT_DICTIONARY;
    else if (max_length<=config->ngram_max_length) *result=GF_TEXT_NGRAMS;
    else *result=config->default_type;
    return GF_OK;
}
