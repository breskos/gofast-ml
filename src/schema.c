/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/schema.h"
#include "gofast/parse.h"
#include <string.h>
#include <math.h>
static int space(unsigned char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f'; }
static int leading_zero(const char *text,size_t n) {
    size_t i;
    if (n<2 || text[0]!='0') return 0;
    for (i=1;i<n;++i) if (text[i]<'0' || text[i]>'9') return 0;
    return 1;
}
gf_status gf_schema_detect(const gf_text_span *values,size_t count,int impute,int duration_hint,
                            gf_schema_column *column,const char **pointers,size_t *lengths,size_t capacity) {
    size_t i,n=0; int gaps=0,numeric=1,boolean=1,duration=1,zero=0; gf_schema_column result;
    gf_datetime_format format; int date,time; double origin; gf_status status;
    if (!values || !count || !column || !pointers || !lengths || (impute!=0 && impute!=1) ||
        (duration_hint!=0 && duration_hint!=1)) return GF_INVALID_ARGUMENT;
    if (capacity<count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<count;++i) {
        size_t start=0,end=values[i].length; int missing=0; double v; int b;
        if (!values[i].data) return GF_INVALID_ARGUMENT;
        while (start<end && space((unsigned char)values[i].data[start])) ++start;
        while (end>start && space((unsigned char)values[i].data[end-1])) --end;
        if (start==end) { gaps=1; continue; }
        if (impute) {
            status=gf_text_is_missing_utf8(values[i].data,values[i].length,&missing); if (status!=GF_OK) return status;
            if (missing) { gaps=1; continue; }
        }
        pointers[n]=values[i].data+start; lengths[n]=end-start;
        if (gf_parse_float(pointers[n],lengths[n],&v)!=GF_OK) numeric=0;
        if (gf_text_parse_boolean_utf8(pointers[n],lengths[n],&b)!=GF_OK) boolean=0;
        if (gf_duration_parse(pointers[n],lengths[n],&v)!=GF_OK) duration=0;
        if (leading_zero(pointers[n],lengths[n])) zero=1;
        ++n;
    }
    memset(&result,0,sizeof result); result.kind=GF_SCHEMA_TEXT; result.has_missing=gaps;
    if (!n) { *column=result; return GF_OK; }
    if (numeric) {
        if (!zero) result.kind=GF_SCHEMA_NUMBER;
        *column=result; return GF_OK;
    }
    {
        size_t present=0;
        for (i=0;i<n;++i) {
            int missing; gf_email_parts email;
            status=gf_text_is_missing_utf8(pointers[i],lengths[i],&missing); if (status!=GF_OK) return status;
            if (missing) continue;
            if (gf_email_parse(pointers[i],lengths[i],&email)!=GF_OK) break;
            ++present;
        }
        if (i==n && present) { result.kind=GF_SCHEMA_EMAIL; *column=result; return GF_OK; }
    }
    {
        size_t present=0;
        for (i=0;i<n;++i) {
            int missing; gf_url_parts url;
            status=gf_text_is_missing_utf8(pointers[i],lengths[i],&missing); if (status!=GF_OK) return status;
            if (missing) continue;
            if (gf_url_parse(pointers[i],lengths[i],NULL,0,&url)!=GF_OK) break;
            ++present;
        }
        if (i==n && present) { result.kind=GF_SCHEMA_URL; *column=result; return GF_OK; }
    }
    {
        size_t present=0;
        for (i=0;i<n;++i) {
            int missing; gf_ip_address address;
            status=gf_text_is_missing_utf8(pointers[i],lengths[i],&missing); if (status!=GF_OK) return status;
            if (missing) continue;
            if (gf_ip_parse(pointers[i],lengths[i],&address)!=GF_OK) break;
            ++present;
        }
        if (i==n && present) { result.kind=GF_SCHEMA_IP; *column=result; return GF_OK; }
    }
    {
        size_t present=0;
        for (i=0;i<n;++i) {
            int missing; gf_phone_parts phone;
            status=gf_text_is_missing_utf8(pointers[i],lengths[i],&missing); if (status!=GF_OK) return status;
            if (missing) continue;
            if (gf_phone_parse(pointers[i],lengths[i],0,&phone)!=GF_OK) break;
            ++present;
        }
        if (i==n && present) { result.kind=GF_SCHEMA_PHONE; *column=result; return GF_OK; }
    }
    {
        size_t present=0;
        for (i=0;i<n;++i) {
            int missing; gf_postal_parts postal;
            status=gf_text_is_missing_utf8(pointers[i],lengths[i],&missing); if (status!=GF_OK) return status;
            if (missing) continue;
            if (gf_postal_parse(pointers[i],lengths[i],0,&postal)!=GF_OK) break;
            ++present;
        }
        if (i==n && present) { result.kind=GF_SCHEMA_POSTAL; *column=result; return GF_OK; }
    }
    if (gaps && !impute) { *column=result; return GF_OK; }
    if (boolean) { result.kind=GF_SCHEMA_BOOLEAN; *column=result; return GF_OK; }
    status=gf_datetime_detect(pointers,lengths,n,&format,&date,&time,&origin);
    if (status==GF_OK && !(duration_hint && !date)) {
        result.kind=GF_SCHEMA_DATETIME; result.datetime.format=format; result.datetime.include_date=date;
        result.datetime.include_time=time; result.datetime.origin=origin; *column=result; return GF_OK;
    }
    if (duration) { result.kind=GF_SCHEMA_DURATION; *column=result; return GF_OK; }
    status=gf_detect_number_format(pointers,lengths,n,&result.number);
    if (status==GF_OK) { result.kind=GF_SCHEMA_FORMATTED_NUMBER; *column=result; return GF_OK; }
    {
        int marked_any=0;
        for (i=0;i<n;++i) {
            double lat,lon; int marked=0;
            status=gf_parse_coordinates(pointers[i],lengths[i],&lat,&lon,&marked);
            if (status!=GF_OK) break;
            marked_any|=marked;
        }
        if (i==n && marked_any) { result.kind=GF_SCHEMA_COORDINATES; *column=result; return GF_OK; }
    }
    {
        size_t width=0;
        for (i=0;i<n;++i) {
            size_t actual=0;
            status=gf_parse_vector(pointers[i],lengths[i],NULL,0,&actual);
            if (status!=GF_OK || (width && actual!=width)) break;
            width=actual;
        }
        if (i==n && width>=2) { result.kind=GF_SCHEMA_VECTOR; result.vector.size=width; }
    }
    *column=result; return GF_OK;
}

static void sift(double *a,size_t root,size_t n) {
    while (root<n/2) {
        size_t child=root*2+1; double tmp;
        if (child+1<n && a[child]<a[child+1]) ++child;
        if (a[root]>=a[child]) break;
        tmp=a[root]; a[root]=a[child]; a[child]=tmp; root=child;
    }
}
static void sort(double *a,size_t n) {
    size_t i;
    for (i=n/2;i>0;--i) sift(a,i-1,n);
    for (i=n;i>1;--i) { double t=a[0]; a[0]=a[i-1]; a[i-1]=t; sift(a,0,i-1); }
}
static gf_status parse_column(const gf_schema_column *c,const gf_text_span *text,double *out) {
    size_t start=0,end=text->length; int b; gf_status status;
    while (start<end && space((unsigned char)text->data[start])) ++start;
    while (end>start && space((unsigned char)text->data[end-1])) --end;
    switch (c->kind) {
    case GF_SCHEMA_NUMBER: return gf_parse_float(text->data+start,end-start,out);
    case GF_SCHEMA_BOOLEAN:
        status=gf_text_parse_boolean_utf8(text->data,text->length,&b);
        if (status==GF_OK) *out=b?1:0;
        return status;
    case GF_SCHEMA_DATETIME: {
        gf_datetime value; status=gf_datetime_parse(text->data,text->length,c->datetime.format,&value);
        if (status==GF_OK) *out=value.unix_seconds;
        return status;
    }
    case GF_SCHEMA_DURATION: return gf_duration_parse(text->data,text->length,out);
    case GF_SCHEMA_FORMATTED_NUMBER: return gf_parse_formatted_number(text->data,text->length,&c->number,out);
    case GF_SCHEMA_VECTOR:
    case GF_SCHEMA_COORDINATES:
    case GF_SCHEMA_ORDINAL:
    case GF_SCHEMA_IP:
    case GF_SCHEMA_EMAIL:
    case GF_SCHEMA_URL:
    case GF_SCHEMA_PHONE:
    case GF_SCHEMA_POSTAL:
    case GF_SCHEMA_TEXT: return GF_INVALID_ARGUMENT;
    }
    return GF_INVALID_ARGUMENT;
}
gf_status gf_schema_fit_impute(const gf_schema_column *column,const gf_text_span *values,size_t values_count,
                                const size_t *indices,size_t selected,double *scratch,size_t cap,double *fill,int *indicator) {
    size_t i,n=0; int gaps=0; gf_status status;
    if (!column || !values || !scratch || !fill || !indicator || column->kind<=GF_SCHEMA_TEXT ||
        column->kind>GF_SCHEMA_FORMATTED_NUMBER) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (cap<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>values_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i; double value; int missing;
        if (row>=values_count) return GF_DIMENSION_MISMATCH;
        if (!values[row].data) return GF_INVALID_ARGUMENT;
        status=gf_text_is_missing_utf8(values[row].data,values[row].length,&missing); if (status!=GF_OK) return status;
        if (missing) { gaps=1; continue; }
        status=parse_column(column,values+row,&value);
        if (status==GF_OK) scratch[n++]=value;
    }
    sort(scratch,n);
    if (!n) *fill=0;
    else if (n%2) *fill=scratch[n/2];
    else *fill=scratch[n/2-1]/2+scratch[n/2]/2;
    *indicator=gaps; return GF_OK;
}
gf_status gf_schema_pipeline_column(const gf_schema_column *schema,size_t input,int impute,double fill,
                                     gf_pipeline_column *out) {
    gf_pipeline_column c;
    if (!schema || !out || (impute!=0 && impute!=1)) return GF_INVALID_ARGUMENT;
    if (impute && !isfinite(fill)) return GF_INVALID_ARGUMENT;
    memset(&c,0,sizeof c); c.input_column=input; c.width=1; c.impute_missing=impute; c.impute_empty=impute; c.imputed_value=fill;
    switch (schema->kind) {
    case GF_SCHEMA_NUMBER: c.kind=GF_COLUMN_NUMBER; break;
    case GF_SCHEMA_BOOLEAN: c.kind=GF_COLUMN_BOOLEAN; break;
    case GF_SCHEMA_DURATION: c.kind=GF_COLUMN_DURATION; break;
    case GF_SCHEMA_DATETIME:
        c.kind=GF_COLUMN_DATETIME; c.encoder=&schema->datetime;
        c.width=(size_t)(schema->datetime.include_date*9+schema->datetime.include_time*3); break;
    case GF_SCHEMA_FORMATTED_NUMBER: c.kind=GF_COLUMN_FORMATTED_NUMBER; c.encoder=&schema->number; break;
    case GF_SCHEMA_VECTOR:
        if (impute && !schema->vector.fills) return GF_INVALID_ARGUMENT;
        c.kind=GF_COLUMN_VECTOR; c.encoder=&schema->vector; c.width=schema->vector.size; break;
    case GF_SCHEMA_COORDINATES:
        c.kind=GF_COLUMN_COORDINATES; c.encoder=&schema->coordinates; c.width=5; break;
    case GF_SCHEMA_ORDINAL:
        c.kind=GF_COLUMN_ORDINAL; c.encoder=&schema->ordinal; break;
    case GF_SCHEMA_IP:
        c.kind=GF_COLUMN_IP; c.encoder=&schema->ip; c.impute_missing=0; c.impute_empty=0;
        if (schema->ip.network && schema->ip.network->count>SIZE_MAX-2) return GF_OVERFLOW;
        c.width=2+(schema->ip.network?schema->ip.network->count:0); break;
    case GF_SCHEMA_PHONE:
    case GF_SCHEMA_POSTAL: {
        const gf_dictionary *parts[3]={NULL,NULL,NULL}; size_t i;
        c.impute_missing=0; c.impute_empty=0; c.width=0;
        if (schema->kind==GF_SCHEMA_PHONE) {
            c.kind=GF_COLUMN_PHONE; c.encoder=&schema->phone;
            parts[0]=schema->phone.country; parts[1]=schema->phone.prefix;
        } else {
            c.kind=GF_COLUMN_POSTAL; c.encoder=&schema->postal;
            parts[0]=schema->postal.code; parts[1]=schema->postal.region; parts[2]=schema->postal.area;
        }
        for (i=0;i<3;++i) if (parts[i]) {
            if (parts[i]->count>SIZE_MAX-c.width) return GF_OVERFLOW;
            c.width+=parts[i]->count;
        }
        if (!c.width) return GF_INVALID_ARGUMENT;
        break;
    }
    case GF_SCHEMA_URL: {
        const gf_dictionary *parts[3]; size_t i;
        c.kind=GF_COLUMN_URL; c.encoder=&schema->url; c.impute_missing=0; c.impute_empty=0; c.width=2;
        parts[0]=schema->url.host; parts[1]=schema->url.tld; parts[2]=schema->url.path;
        for (i=0;i<3;++i) if (parts[i]) {
            if (parts[i]->count>SIZE_MAX-c.width) return GF_OVERFLOW;
            c.width+=parts[i]->count;
        }
        break;
    }
    case GF_SCHEMA_EMAIL:
        c.kind=GF_COLUMN_EMAIL; c.encoder=&schema->email; c.impute_missing=0; c.impute_empty=0;
        if (schema->email.domain && schema->email.domain->count>SIZE_MAX-1) return GF_OVERFLOW;
        c.width=1+(schema->email.domain?schema->email.domain->count:0);
        if (schema->email.tld && schema->email.tld->count>SIZE_MAX-c.width) return GF_OVERFLOW;
        if (schema->email.tld) c.width+=schema->email.tld->count;
        break;
    case GF_SCHEMA_TEXT:
        if (schema->text_width) {
            if (schema->text_kind!=GF_COLUMN_HASH_UTF8 && schema->text_kind!=GF_COLUMN_DICTIONARY_UTF8 &&
                schema->text_kind!=GF_COLUMN_TFIDF_UTF8 && schema->text_kind!=GF_COLUMN_NGRAMS_UTF8 &&
                schema->text_kind!=GF_COLUMN_TAGS_UTF8) return GF_INVALID_ARGUMENT;
            c.kind=schema->text_kind; c.encoder=schema->text_encoder; c.width=schema->text_width;
        } else {
            if (!schema->text_dictionary || schema->text_dictionary->mode!=GF_DICTIONARY_WHOLE ||
                !schema->text_dictionary->count) return GF_INVALID_ARGUMENT;
            c.kind=GF_COLUMN_DICTIONARY_UTF8; c.encoder=schema->text_dictionary; c.width=schema->text_dictionary->count;
        }
        c.impute_missing=0; c.impute_empty=0; break;
    default: return GF_INVALID_ARGUMENT;
    }
    *out=c; return GF_OK;
}

gf_status gf_schema_fit_vector_impute(const gf_schema_column *column,const gf_text_span *values,size_t values_count,
                                       const size_t *indices,size_t selected,double *scratch,size_t cap,
                                       double *fills,size_t fill_count,int *indicator) {
    size_t i,j,n=0,width,needed; double *row; int gaps=0;
    if (!column || (column->kind!=GF_SCHEMA_VECTOR && column->kind!=GF_SCHEMA_COORDINATES) ||
        !values || !scratch || !fills || !indicator ||
        (column->kind==GF_SCHEMA_VECTOR && column->vector.size<2)) return GF_INVALID_ARGUMENT;
    width=column->kind==GF_SCHEMA_COORDINATES?2:column->vector.size;
    if (selected==SIZE_MAX || selected+1>SIZE_MAX/width || (selected+1)*width>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    needed=(selected+1)*width;
    if (cap<needed || fill_count<width) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>values_count) return GF_DIMENSION_MISMATCH;
    row=scratch+selected*width;
    for (i=0;i<selected;++i) {
        size_t index=indices?indices[i]:i,actual=0; int missing; gf_status status;
        if (index>=values_count) return GF_DIMENSION_MISMATCH;
        if (!values[index].data) return GF_INVALID_ARGUMENT;
        status=gf_text_is_missing_utf8(values[index].data,values[index].length,&missing); if (status!=GF_OK) return status;
        if (missing) { gaps=1; continue; }
        if (column->kind==GF_SCHEMA_COORDINATES) {
            int marked; status=gf_parse_coordinates(values[index].data,values[index].length,row,row+1,&marked);
            actual=status==GF_OK?2:0;
        } else status=gf_parse_vector(values[index].data,values[index].length,row,width,&actual);
        if (status!=GF_OK || actual!=width) continue;
        for (j=0;j<width;++j) scratch[j*selected+n]=row[j];
        ++n;
    }
    for (j=0;j<width;++j) {
        double *values_for_column=scratch+j*selected;
        sort(values_for_column,n);
        if (!n) fills[j]=0;
        else if (n%2) fills[j]=values_for_column[n/2];
        else fills[j]=values_for_column[n/2-1]/2+values_for_column[n/2]/2;
    }
    *indicator=gaps; return GF_OK;
}

gf_status gf_schema_refine_ordinal(gf_schema_column *column,const gf_text_span *values,size_t count,
                                    int skip_missing,char *scratch,size_t cap) {
    gf_ordinal ordinal; gf_status status;
    if (!column || column->kind!=GF_SCHEMA_TEXT) return GF_INVALID_ARGUMENT;
    status=gf_ordinal_detect(values,count,skip_missing,scratch,cap,&ordinal);
    if (status==GF_INVALID_FORMAT) return GF_OK;
    if (status!=GF_OK) return status;
    column->kind=GF_SCHEMA_ORDINAL; column->ordinal=ordinal; return GF_OK;
}
gf_status gf_schema_fit_ordinal_impute(const gf_schema_column *column,const gf_text_span *values,size_t values_count,
                                        const size_t *indices,size_t selected,double *scratch,size_t cap,
                                        char *text_scratch,size_t text_capacity,double *fill,int *indicator) {
    size_t i,n=0; int gaps=0;
    if (!column || column->kind!=GF_SCHEMA_ORDINAL || !values || !scratch || !text_scratch || !fill || !indicator)
        return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (cap<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>values_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i,index; int missing; gf_status status;
        if (row>=values_count) return GF_DIMENSION_MISMATCH;
        if (!values[row].data) return GF_INVALID_ARGUMENT;
        status=gf_text_is_missing_utf8(values[row].data,values[row].length,&missing); if (status!=GF_OK) return status;
        if (missing) { gaps=1; continue; }
        status=gf_ordinal_encode(&column->ordinal,values[row].data,values[row].length,text_scratch,text_capacity,&index);
        if (status==GF_BUFFER_TOO_SMALL) return status;
        if (status==GF_OK) scratch[n++]=(double)index;
    }
    sort(scratch,n);
    if (!n) *fill=0;
    else if (n%2) *fill=scratch[n/2];
    else *fill=scratch[n/2-1]/2+scratch[n/2]/2;
    *indicator=gaps; return GF_OK;
}

static unsigned char lower_ascii(unsigned char c) { return c>='A' && c<='Z'?(unsigned char)(c-'A'+'a'):c; }
static int word_equal(const char *name,size_t n,const char *word) {
    size_t i; if (strlen(word)!=n) return 0;
    for (i=0;i<n;++i) if (lower_ascii((unsigned char)name[i])!=(unsigned char)word[i]) return 0;
    return 1;
}
static int contains(const char *name,size_t n,const char *part) {
    size_t i,j,m=strlen(part); if (m>n) return 0;
    for (i=0;i<=n-m;++i) {
        for (j=0;j<m && lower_ascii((unsigned char)name[i+j])==(unsigned char)part[j];++j) {}
        if (j==m) return 1;
    }
    return 0;
}
static int hint(const char *name,size_t n,const char *const *words,size_t nw,const char *const *parts,size_t np) {
    size_t i=0,j,start;
    for (j=0;j<np;++j) if (contains(name,n,parts[j])) return 1;
    while (i<n) {
        unsigned char c=(unsigned char)name[i];
        if (!((c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9'))) { ++i; continue; }
        start=i++;
        while (i<n) {
            unsigned char cur=(unsigned char)name[i],prev=(unsigned char)name[i-1];
            if (!((cur>='a' && cur<='z') || (cur>='A' && cur<='Z') || (cur>='0' && cur<='9')) ||
                (cur>='A' && cur<='Z' && prev>='a' && prev<='z')) break;
            ++i;
        }
        for (j=0;j<nw;++j) if (word_equal(name+start,i-start,words[j])) return 1;
    }
    return 0;
}
gf_status gf_schema_detect_named(const char *name,size_t name_len,const gf_text_span *values,size_t count,int impute,
                                  gf_schema_column *column,const char **pointers,size_t *lengths,size_t cap,
                                  char *scratch,size_t scratch_cap) {
    static const char *const unix_words[]={"time","ts","date","created","updated","modified","deleted","at","on","when","zeit","datum","seen","login","signup"};
    static const char *const unix_parts[]={"timestamp","epoch","unix","zeitstempel","datetime"};
    static const char *const postal_words[]={"plz","zip","postal","postcode","zipcode","cap","npa"};
    static const char *const postal_parts[]={"postleitzahl","postalcode","postcode","zipcode","postal_code","post_code"};
    static const char *const phone_words[]={"tel","fax","cell","handy","mobile","mobil","phone"};
    static const char *const phone_parts[]={"phone","telefon","telephone","rufnummer","mobilnummer","handynummer"};
    static const char *const coord_words[]={"lat","lon","lng","latlon","latlng","coord","coords","geo","gps","location","position","pos","standort","ort","place"};
    static const char *const coord_parts[]={"coordinate","koordinat","latitude","longitude","geolocation"};
    static const char *const duration_parts[]={"duration","dauer","elapsed","spent","length","laenge","runtime","laufzeit"};
    gf_schema_column result; size_t i,n=0; int duration_hint; gf_status status;
    if (!name || !column || (!scratch && scratch_cap)) return GF_INVALID_ARGUMENT;
    duration_hint=hint(name,name_len,NULL,0,duration_parts,sizeof duration_parts/sizeof duration_parts[0]);
    status=gf_schema_detect(values,count,impute,duration_hint,&result,pointers,lengths,cap); if (status!=GF_OK) return status;
    for (i=0;i<count;++i) {
        size_t start=0,end=values[i].length; int missing=0;
        while (start<end && space((unsigned char)values[i].data[start])) ++start;
        while (end>start && space((unsigned char)values[i].data[end-1])) --end;
        if (start==end) continue;
        if (impute) { status=gf_text_is_missing_utf8(values[i].data,values[i].length,&missing); if (status!=GF_OK) return status; }
        if (missing) continue;
        pointers[n]=values[i].data+start; lengths[n]=end-start; ++n;
    }
    if (n && result.kind==GF_SCHEMA_NUMBER && hint(name,name_len,unix_words,sizeof unix_words/sizeof unix_words[0],
                                                     unix_parts,sizeof unix_parts/sizeof unix_parts[0])) {
        gf_datetime_format f; int d,t; double origin;
        status=gf_datetime_detect(pointers,lengths,n,&f,&d,&t,&origin);
        if (status==GF_OK && (f==GF_DATE_UNIX_SECONDS || f==GF_DATE_UNIX_MILLISECONDS)) {
            result.kind=GF_SCHEMA_DATETIME; result.datetime.format=f; result.datetime.include_date=d;
            result.datetime.include_time=t; result.datetime.origin=origin; *column=result; return GF_OK;
        }
    }
    if (n && (result.kind==GF_SCHEMA_NUMBER || result.kind==GF_SCHEMA_TEXT) &&
        hint(name,name_len,postal_words,sizeof postal_words/sizeof postal_words[0],postal_parts,sizeof postal_parts/sizeof postal_parts[0])) {
        size_t width=0;
        for (i=0;i<n;++i) {
            gf_postal_parts p; size_t j; int digits=1;
            if (gf_postal_parse(pointers[i],lengths[i],1,&p)!=GF_OK) break;
            for (j=0;j<lengths[i];++j) if (pointers[i][j]<'0' || pointers[i][j]>'9') digits=0;
            if (result.kind==GF_SCHEMA_NUMBER && (!digits || lengths[i]<4 || lengths[i]>5 || (width && width!=lengths[i]))) break;
            width=lengths[i];
        }
        if (i==n) { result.kind=GF_SCHEMA_POSTAL; *column=result; return GF_OK; }
    }
    if (n && (result.kind==GF_SCHEMA_NUMBER || result.kind==GF_SCHEMA_TEXT) &&
        hint(name,name_len,phone_words,sizeof phone_words/sizeof phone_words[0],phone_parts,sizeof phone_parts/sizeof phone_parts[0])) {
        for (i=0;i<n;++i) {
            gf_phone_parts p; size_t j;
            if (gf_phone_parse(pointers[i],lengths[i],1,&p)!=GF_OK) break;
            if (result.kind==GF_SCHEMA_NUMBER) {
                if (lengths[i]<6) break;
                for (j=0;j<lengths[i] && pointers[i][j]>='0' && pointers[i][j]<='9';++j) {}
                if (j!=lengths[i]) break;
            }
        }
        if (i==n) { result.kind=GF_SCHEMA_PHONE; *column=result; return GF_OK; }
    }
    if (n && (result.kind==GF_SCHEMA_TEXT || result.kind==GF_SCHEMA_VECTOR) &&
        hint(name,name_len,coord_words,sizeof coord_words/sizeof coord_words[0],coord_parts,sizeof coord_parts/sizeof coord_parts[0])) {
        for (i=0;i<n;++i) { double lat,lon; int marked; if (gf_parse_coordinates(pointers[i],lengths[i],&lat,&lon,&marked)!=GF_OK) break; }
        if (i==n) { result.kind=GF_SCHEMA_COORDINATES; *column=result; return GF_OK; }
    }
    if (result.kind==GF_SCHEMA_TEXT && scratch) {
        status=gf_schema_refine_ordinal(&result,values,count,impute,scratch,scratch_cap); if (status!=GF_OK) return status;
    }
    *column=result; return GF_OK;
}

gf_status gf_schema_detect_table(const gf_text_span *records,size_t record_count,size_t fields,
                                  const gf_text_span *names,const unsigned char *ignored,const size_t *indices,
                                  size_t selected,int impute,gf_schema_column *results,size_t result_capacity,
                                  gf_text_span *column_values,const char **pointers,size_t *lengths,size_t workspace_count,
                                  char *scratch,size_t scratch_capacity) {
    size_t i,j; gf_status status;
    if (!records || !fields || !selected || !results || !column_values || !pointers || !lengths ||
        (!scratch && scratch_capacity) || (impute!=0 && impute!=1)) return GF_INVALID_ARGUMENT;
    if (record_count>SIZE_MAX/fields || record_count*fields>SIZE_MAX/sizeof(*records) ||
        fields>SIZE_MAX/sizeof(*results) || selected>SIZE_MAX/sizeof(*column_values)) return GF_OVERFLOW;
    if (result_capacity<fields || workspace_count<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (j=0;j<fields;++j) {
        if (ignored && ignored[j]) { memset(results+j,0,sizeof(*results)); continue; }
        if (names && !names[j].data) return GF_INVALID_ARGUMENT;
        for (i=0;i<selected;++i) {
            size_t row=indices?indices[i]:i;
            if (row>=record_count) return GF_DIMENSION_MISMATCH;
            column_values[i]=records[row*fields+j];
        }
        status=gf_schema_detect_named(names?names[j].data:"",names?names[j].length:0,
                                       column_values,selected,impute,results+j,pointers,lengths,workspace_count,
                                       scratch,scratch_capacity);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}

gf_status gf_schema_build_pipeline(const gf_schema_column *schemas,size_t fields,const unsigned char *ignored,
                                     int impute,const double *fills,const unsigned char *indicator,
                                     gf_pipeline_column *columns,size_t capacity,gf_pipeline *out) {
    size_t i,n=0,width=0; gf_pipeline result; gf_status status;
    if (!schemas || !fields || !columns || !out || (impute!=0 && impute!=1) || (impute && !fills))
        return GF_INVALID_ARGUMENT;
    for (i=0;i<fields;++i) {
        gf_pipeline_column c;
        if (ignored && ignored[i]) continue;
        if (n==capacity) return GF_BUFFER_TOO_SMALL;
        status=gf_schema_pipeline_column(schemas+i,i,impute,impute?fills[i]:0,&c); if (status!=GF_OK) return status;
        if (c.width>SIZE_MAX-width) return GF_OVERFLOW;
        width+=c.width; columns[n++]=c;
        if (indicator && indicator[i]) {
            gf_pipeline_column marker;
            if (!impute || schemas[i].kind==GF_SCHEMA_TEXT || schemas[i].kind>=GF_SCHEMA_IP) return GF_INVALID_ARGUMENT;
            if (n==capacity) return GF_BUFFER_TOO_SMALL;
            if (width==SIZE_MAX) return GF_OVERFLOW;
            memset(&marker,0,sizeof marker); marker.input_column=i; marker.kind=GF_COLUMN_MISSING_INDICATOR; marker.width=1;
            columns[n++]=marker; ++width;
        }
    }
    if (!n || !width) return GF_INVALID_ARGUMENT;
    result.columns=columns; result.column_count=n; result.offsets=NULL; result.factors=NULL; result.feature_count=width;
    status=gf_pipeline_validate(&result); if (status!=GF_OK) return status;
    *out=result; return GF_OK;
}

gf_status gf_schema_fit_table_imputation(gf_schema_column *schemas,size_t fields,const gf_text_span *records,
                                          size_t record_count,const unsigned char *ignored,const size_t *indices,
                                          size_t selected,double *fills,unsigned char *indicators,size_t fill_capacity,
                                          double *components,size_t component_capacity,size_t *components_written,
                                          gf_text_span *column_values,size_t workspace_count,double *scratch,size_t scratch_count,
                                          char *text_scratch,size_t text_capacity) {
    size_t i,j,used=0; gf_status status;
    if (!schemas || !fields || !records || !selected || !fills || !indicators || !components_written ||
        !column_values || !scratch || (!components && component_capacity) || (!text_scratch && text_capacity))
        return GF_INVALID_ARGUMENT;
    if (record_count>SIZE_MAX/fields || record_count*fields>SIZE_MAX/sizeof(*records) ||
        fields>SIZE_MAX/sizeof(*schemas) || selected>SIZE_MAX/sizeof(*column_values)) return GF_OVERFLOW;
    if (fill_capacity<fields || workspace_count<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (j=0;j<fields;++j) {
        double fill=0; int indicator=0; gf_schema_kind kind=schemas[j].kind;
        fills[j]=0; indicators[j]=0;
        if (ignored && ignored[j]) continue;
        if (kind<GF_SCHEMA_TEXT || kind>GF_SCHEMA_POSTAL) return GF_INVALID_ARGUMENT;
        if (kind==GF_SCHEMA_TEXT || kind>=GF_SCHEMA_IP) continue;
        for (i=0;i<selected;++i) {
            size_t row=indices?indices[i]:i;
            if (row>=record_count) return GF_DIMENSION_MISMATCH;
            column_values[i]=records[row*fields+j];
        }
        if (kind==GF_SCHEMA_VECTOR || kind==GF_SCHEMA_COORDINATES) {
            double coordinates[2],*destination; size_t width=kind==GF_SCHEMA_COORDINATES?2:schemas[j].vector.size;
            if (kind==GF_SCHEMA_VECTOR) {
                if (!components || used>component_capacity || width>component_capacity-used) return GF_BUFFER_TOO_SMALL;
                destination=components+used;
            } else destination=coordinates;
            status=gf_schema_fit_vector_impute(schemas+j,column_values,selected,NULL,selected,scratch,scratch_count,
                                                destination,width,&indicator);
            if (status!=GF_OK) return status;
            if (kind==GF_SCHEMA_VECTOR) { schemas[j].vector.fills=destination; used+=width; }
            else { schemas[j].coordinates.latitude=coordinates[0]; schemas[j].coordinates.longitude=coordinates[1]; }
        } else if (kind==GF_SCHEMA_ORDINAL) {
            if (!text_scratch) return GF_INVALID_ARGUMENT;
            status=gf_schema_fit_ordinal_impute(schemas+j,column_values,selected,NULL,selected,scratch,scratch_count,
                                                 text_scratch,text_capacity,&fill,&indicator);
            if (status!=GF_OK) return status;
        } else {
            status=gf_schema_fit_impute(schemas+j,column_values,selected,NULL,selected,scratch,scratch_count,&fill,&indicator);
            if (status!=GF_OK) return status;
        }
        fills[j]=fill; indicators[j]=(unsigned char)(indicator!=0);
    }
    *components_written=used; return GF_OK;
}

gf_status gf_schema_text_config_default(gf_schema_text_config *config) {
    gf_schema_text_config result; gf_status status;
    if (!config) return GF_INVALID_ARGUMENT;
    memset(&result,0,sizeof result);
    status=gf_text_scan_config_default(&result.scan); if (status!=GF_OK) return status;
    result.auto_select=1; result.type=GF_TEXT_DICTIONARY;
    result.hash_dimensions=256; result.tfidf_max_terms=1000;
    result.ngram_size=3; result.ngram_max_capacity=100; result.ngram_crop_ratio=.05;
    *config=result; return GF_OK;
}
gf_status gf_schema_fit_text(gf_schema_column *schema,size_t field,const gf_text_span *records,
                              size_t record_count,size_t fields,const size_t *indices,size_t selected,
                              const gf_schema_text_config *cfg,gf_schema_text_storage *s,
                              gf_text_span *documents,size_t document_capacity,gf_text_encoder_type *chosen) {
    size_t i,width=0; gf_status status; gf_text_encoder_type type; gf_column_kind kind=GF_COLUMN_HASH_UTF8;
    const void *encoder=NULL; gf_text_scan_storage scan;
    if (!schema || schema->kind!=GF_SCHEMA_TEXT || !records || !fields || field>=fields || !selected ||
        !cfg || !s || !documents || !chosen || (cfg->auto_select!=0 && cfg->auto_select!=1)) return GF_INVALID_ARGUMENT;
    if (record_count>SIZE_MAX/fields || record_count*fields>SIZE_MAX/sizeof(*records) ||
        selected>SIZE_MAX/sizeof(*documents)) return GF_OVERFLOW;
    if (document_capacity<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        if (row>=record_count) return GF_DIMENSION_MISMATCH;
        documents[i]=records[row*fields+field];
        if (!documents[i].data) return GF_INVALID_ARGUMENT;
    }
    type=cfg->type;
    if (cfg->auto_select) {
        scan.entries=s->entries; scan.entry_capacity=s->entry_capacity; scan.text=s->text; scan.text_capacity=s->text_capacity;
        scan.scratch=s->scratch; scan.scratch_capacity=s->scratch_capacity;
        scan.combination=s->combination; scan.combination_capacity=s->combination_capacity;
        status=gf_text_choose_utf8(documents,selected,&cfg->scan,&scan,&type); if (status!=GF_OK) return status;
    }
    switch (type) {
    case GF_TEXT_DICTIONARY:
    case GF_TEXT_SPLIT_DICTIONARY:
        status=gf_dictionary_fit_utf8(&s->dictionary,type==GF_TEXT_DICTIONARY?GF_DICTIONARY_WHOLE:GF_DICTIONARY_TOKENS,
                                      documents,selected,s->entries,s->entry_capacity,s->text,s->text_capacity,
                                      s->scratch,s->scratch_capacity);
        if (status!=GF_OK) return status;
        kind=GF_COLUMN_DICTIONARY_UTF8; encoder=&s->dictionary; width=s->dictionary.count; break;
    case GF_TEXT_TFIDF:
        status=gf_tfidf_fit_utf8(&s->tfidf,documents,selected,cfg->tfidf_max_terms,s->terms,s->term_capacity,
                                  s->text,s->text_capacity,s->scratch,s->scratch_capacity);
        if (status!=GF_OK) return status;
        kind=GF_COLUMN_TFIDF_UTF8; encoder=&s->tfidf; width=s->tfidf.count; break;
    case GF_TEXT_NGRAMS:
        status=gf_ngrams_fit_utf8(&s->ngrams,documents,selected,cfg->ngram_size,cfg->ngram_max_capacity,
                                   cfg->ngram_crop_ratio,s->terms,s->term_capacity,s->text,s->text_capacity,
                                   s->scratch,s->scratch_capacity);
        if (status!=GF_OK) return status;
        kind=GF_COLUMN_NGRAMS_UTF8; encoder=&s->ngrams; width=s->ngrams.count; break;
    case GF_TEXT_TAGS:
        status=gf_tags_fit_utf8(&s->tags,documents,selected,s->entries,s->entry_capacity,s->text,s->text_capacity,
                                  s->scratch,s->scratch_capacity);
        if (status!=GF_OK) return status;
        kind=GF_COLUMN_TAGS_UTF8; encoder=&s->tags; width=s->tags.dictionary.count; break;
    case GF_TEXT_HASHING:
        width=cfg->hash_dimensions; break;
    default: return GF_INVALID_ARGUMENT;
    }
    if (!width || width>SIZE_MAX/sizeof(double)) return GF_INVALID_ARGUMENT;
    schema->text_kind=kind; schema->text_encoder=encoder; schema->text_width=width;
    schema->text_dictionary=NULL; *chosen=type; return GF_OK;
}
gf_status gf_schema_fit_text_table(gf_schema_column *schemas,size_t fields,const gf_text_span *records,
                                    size_t record_count,const unsigned char *ignored,const size_t *indices,
                                    size_t selected,const gf_schema_text_config *config,gf_schema_text_storage *storages,
                                    size_t storage_count,gf_text_span *documents,size_t document_capacity,
                                    gf_text_encoder_type *chosen,size_t chosen_capacity) {
    size_t i; gf_status status;
    if (!schemas || !fields || !records || !selected || !config || !storages || !documents || !chosen)
        return GF_INVALID_ARGUMENT;
    if (fields>SIZE_MAX/sizeof(*schemas) || fields>SIZE_MAX/sizeof(*storages) || fields>SIZE_MAX/sizeof(*chosen))
        return GF_OVERFLOW;
    if (storage_count<fields || chosen_capacity<fields || document_capacity<selected) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<fields;++i) {
        if ((ignored && ignored[i]) || schemas[i].kind!=GF_SCHEMA_TEXT) continue;
        status=gf_schema_fit_text(schemas+i,i,records,record_count,fields,indices,selected,config,storages+i,
                                   documents,document_capacity,chosen+i);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}
gf_status gf_schema_fit_structured(gf_schema_column *schema,size_t field,const gf_text_span *records,
                                    size_t record_count,size_t fields,const size_t *indices,size_t selected,
                                    size_t max_entries,gf_dictionary *models,size_t model_count,
                                    gf_structured_dictionary_storage *storages,size_t storage_count,
                                    gf_text_span *column_values,size_t value_capacity) {
    gf_structured_part parts[3]; size_t count,i; gf_status status;
    if (!schema || !records || !fields || field>=fields || !selected || !max_entries || !models || !storages ||
        !column_values) return GF_INVALID_ARGUMENT;
    switch (schema->kind) {
    case GF_SCHEMA_IP: count=1; parts[0]=GF_PART_IP_NETWORK; break;
    case GF_SCHEMA_EMAIL: count=2; parts[0]=GF_PART_EMAIL_DOMAIN; parts[1]=GF_PART_EMAIL_TLD; break;
    case GF_SCHEMA_URL: count=3; parts[0]=GF_PART_URL_HOST; parts[1]=GF_PART_URL_TLD; parts[2]=GF_PART_URL_PATH; break;
    case GF_SCHEMA_PHONE: count=2; parts[0]=GF_PART_PHONE_COUNTRY; parts[1]=GF_PART_PHONE_PREFIX; break;
    case GF_SCHEMA_POSTAL: count=3; parts[0]=GF_PART_POSTAL_CODE; parts[1]=GF_PART_POSTAL_REGION;
        parts[2]=GF_PART_POSTAL_AREA; break;
    default: return GF_INVALID_ARGUMENT;
    }
    if (model_count<count || storage_count<count || value_capacity<selected) return GF_BUFFER_TOO_SMALL;
    if (record_count>SIZE_MAX/fields || record_count*fields>SIZE_MAX/sizeof(*records) ||
        selected>SIZE_MAX/sizeof(*column_values)) return GF_OVERFLOW;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        if (row>=record_count) return GF_DIMENSION_MISMATCH;
        column_values[i]=records[row*fields+field];
        if (!column_values[i].data) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<count;++i) {
        status=gf_structured_dictionary_fit(models+i,parts[i],column_values,selected,NULL,selected,max_entries,storages+i);
        if (status!=GF_OK) return status;
    }
    switch (schema->kind) {
    case GF_SCHEMA_IP: schema->ip.network=models; break;
    case GF_SCHEMA_EMAIL: schema->email.domain=models; schema->email.tld=models+1; break;
    case GF_SCHEMA_URL: schema->url.host=models; schema->url.tld=models+1; schema->url.path=models+2; break;
    case GF_SCHEMA_PHONE: schema->phone.country=models; schema->phone.prefix=models+1; break;
    case GF_SCHEMA_POSTAL: schema->postal.code=models; schema->postal.region=models+1; schema->postal.area=models+2; break;
    default: return GF_INVALID_ARGUMENT;
    }
    return GF_OK;
}
static int schema_span_compare(gf_text_span a,gf_text_span b) {
    size_t common=a.length<b.length?a.length:b.length; int order=memcmp(a.data,b.data,common);
    if (order) return order;
    return a.length<b.length?-1:(a.length>b.length?1:0);
}
static gf_status target_span(const gf_text_span *records,size_t rows,size_t fields,size_t field,size_t row,gf_text_span *out) {
    gf_text_span value; size_t begin=0,end;
    if (row>=rows) return GF_DIMENSION_MISMATCH;
    value=records[row*fields+field]; if (!value.data) return GF_INVALID_ARGUMENT;
    end=value.length;
    while (begin<end && space((unsigned char)value.data[begin])) ++begin;
    while (end>begin && space((unsigned char)value.data[end-1])) --end;
    if (begin==end) return GF_INVALID_ARGUMENT;
    out->data=value.data+begin; out->length=end-begin; return GF_OK;
}
static gf_status targets_valid(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                const size_t *indices,size_t selected,size_t capacity) {
    if (!records || !fields || field>=fields || !selected) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/fields || rows*fields>SIZE_MAX/sizeof(*records)) return GF_OVERFLOW;
    if (capacity<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>rows) return GF_DIMENSION_MISMATCH;
    return GF_OK;
}
gf_status gf_schema_fit_labels(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                const size_t *indices,size_t selected,gf_text_span *labels,size_t capacity,size_t *count) {
    size_t i,n=0; gf_status status;
    if (!labels || !count) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/sizeof(*labels)) return GF_OVERFLOW;
    /* Unique labels can be fewer than selected, so check only input layout here. */
    status=targets_valid(records,rows,fields,field,indices,selected,selected); if (status!=GF_OK) return status;
    for (i=0;i<selected;++i) {
        gf_text_span value; size_t left=0,right=n,pos;
        status=target_span(records,rows,fields,field,indices?indices[i]:i,&value); if (status!=GF_OK) return status;
        while (left<right) { size_t mid=left+(right-left)/2;
            if (schema_span_compare(labels[mid],value)<0) left=mid+1; else right=mid;
        }
        pos=left;
        if (pos<n && !schema_span_compare(labels[pos],value)) continue;
        if (n==capacity) return GF_BUFFER_TOO_SMALL;
        memmove(labels+pos+1,labels+pos,(n-pos)*sizeof(*labels)); labels[pos]=value; ++n;
    }
    *count=n; return GF_OK;
}
gf_status gf_schema_class_targets(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                   const size_t *indices,size_t selected,const gf_text_span *labels,size_t count,
                                   size_t *output,size_t capacity) {
    size_t i; gf_status status=targets_valid(records,rows,fields,field,indices,selected,capacity);
    if (status!=GF_OK) return status;
    if (!labels || !count || !output) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*labels) || selected>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    for (i=0;i<count;++i) if (!labels[i].data || !labels[i].length || (i && schema_span_compare(labels[i-1],labels[i])>=0))
        return GF_INVALID_ARGUMENT;
    for (i=0;i<selected;++i) {
        gf_text_span value; size_t lo=0,hi=count;
        status=target_span(records,rows,fields,field,indices?indices[i]:i,&value); if (status!=GF_OK) return status;
        while (lo<hi) { size_t mid=lo+(hi-lo)/2;
            if (schema_span_compare(labels[mid],value)<0) lo=mid+1; else hi=mid;
        }
        if (lo==count || schema_span_compare(labels[lo],value)) return GF_INVALID_ARGUMENT;
        output[i]=lo;
    }
    return GF_OK;
}
gf_status gf_schema_regression_targets(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                        const size_t *indices,size_t selected,double *output,size_t capacity) {
    size_t i; gf_status status=targets_valid(records,rows,fields,field,indices,selected,capacity);
    if (status!=GF_OK) return status;
    if (!output) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    for (i=0;i<selected;++i) {
        gf_text_span value;
        status=target_span(records,rows,fields,field,indices?indices[i]:i,&value); if (status!=GF_OK) return status;
        status=gf_parse_float(value.data,value.length,output+i); if (status!=GF_OK) return status;
    }
    return GF_OK;
}
gf_status gf_schema_one_hot_targets(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                     const size_t *indices,size_t selected,const gf_text_span *labels,size_t count,
                                     double *output,size_t capacity) {
    size_t i,j; gf_status status=targets_valid(records,rows,fields,field,indices,selected,selected);
    if (status!=GF_OK) return status;
    if (!labels || count<2 || !output) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/count || selected*count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (capacity<selected*count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<count;++i) if (!labels[i].data || !labels[i].length ||
        (i && schema_span_compare(labels[i-1],labels[i])>=0)) return GF_INVALID_ARGUMENT;
    for (i=0;i<selected;++i) {
        gf_text_span value; size_t lo=0,hi=count;
        status=target_span(records,rows,fields,field,indices?indices[i]:i,&value); if (status!=GF_OK) return status;
        while (lo<hi) { size_t mid=lo+(hi-lo)/2;
            if (schema_span_compare(labels[mid],value)<0) lo=mid+1; else hi=mid;
        }
        if (lo==count || schema_span_compare(labels[lo],value)) return GF_INVALID_ARGUMENT;
        for (j=0;j<count;++j) output[i*count+j]=j==lo?1:0;
    }
    return GF_OK;
}
gf_status gf_schema_fit_target_scaler(const gf_text_span *records,size_t rows,size_t fields,size_t field,
                                       const size_t *indices,size_t selected,gf_scale_method method,
                                       double *work,size_t capacity,double *offset,double *factor) {
    gf_status status;
    if (!work || !offset || !factor || (method!=GF_STANDARDIZE && method!=GF_MIN_MAX)) return GF_INVALID_ARGUMENT;
    status=gf_schema_regression_targets(records,rows,fields,field,indices,selected,work,capacity);
    if (status!=GF_OK) return status;
    return gf_scaler_fit(work,selected,1,method,offset,factor);
}
gf_status gf_schema_target_scale(const double *input,size_t count,double offset,double factor,int inverse,
                                  double *output,size_t capacity) {
    size_t i;
    if (!input || !output || !count || !isfinite(offset) || !isfinite(factor) || factor==0 ||
        (inverse!=0 && inverse!=1)) return GF_INVALID_ARGUMENT;
    if (capacity<count) return GF_BUFFER_TOO_SMALL;
    if (count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    for (i=0;i<count;++i) {
        double value;
        if (!isfinite(input[i])) return GF_INVALID_ARGUMENT;
        value=inverse?input[i]/factor+offset:(input[i]-offset)*factor;
        if (!isfinite(value)) return GF_OVERFLOW;
        output[i]=value;
    }
    return GF_OK;
}
