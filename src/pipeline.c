/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/pipeline.h"
#include "gofast/parse.h"
#include "gofast/linear.h"
#include <float.h>
#include <math.h>
#include <string.h>
static int space(unsigned char c) {
    return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f';
}
static gf_status parse_numeric(const gf_pipeline_column *c,const char *text,size_t len,double *out) {
    size_t begin=0,end=len;
    if (c->impute_missing) {
        int missing; gf_status status=gf_text_is_missing_utf8(text,len,&missing);
        if (status!=GF_OK) return status;
        if (missing) { *out=c->imputed_value; return GF_OK; }
    }
    while (begin<end && space((unsigned char)text[begin])) ++begin;
    while (end>begin && space((unsigned char)text[end-1])) --end;
    if (begin==end) {
        if (!c->impute_empty) return GF_INVALID_FORMAT;
        *out=c->imputed_value; return GF_OK;
    }
    return gf_parse_float(text+begin,end-begin,out);
}
static gf_status parse_boolean(const gf_pipeline_column *c,const char *text,size_t len,double *out) {
    size_t begin=0,end=len; int value; gf_status status;
    if (c->impute_missing) {
        int missing; status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
        if (missing) { *out=c->imputed_value; return GF_OK; }
    }
    while (begin<end && space((unsigned char)text[begin])) ++begin;
    while (end>begin && space((unsigned char)text[end-1])) --end;
    if (begin==end && c->impute_empty) { *out=c->imputed_value; return GF_OK; }
    status=gf_text_parse_boolean_utf8(text,len,&value); if (status!=GF_OK) return status;
    *out=value?1:0; return GF_OK;
}
gf_status gf_pipeline_validate(const gf_pipeline *p) {
    size_t i,total=0;
    if (!p || !p->columns || !p->column_count || !p->feature_count ||
        ((p->offsets==NULL)!=(p->factors==NULL))) return GF_INVALID_ARGUMENT;
    for (i=0;i<p->column_count;++i) {
        const gf_pipeline_column *c=&p->columns[i];
        if (c->kind<GF_COLUMN_NUMBER || c->kind>GF_COLUMN_POSTAL || !c->width ||
            (c->impute_empty!=0 && c->impute_empty!=1) || (c->impute_missing!=0 && c->impute_missing!=1)) return GF_INVALID_ARGUMENT;
        if ((c->impute_empty || c->impute_missing) &&
            (c->kind==GF_COLUMN_NUMBER || c->kind==GF_COLUMN_FLOAT_CATEGORY || c->kind==GF_COLUMN_BOOLEAN || c->kind==GF_COLUMN_DURATION ||
             c->kind==GF_COLUMN_FORMATTED_NUMBER || c->kind==GF_COLUMN_DATETIME || c->kind==GF_COLUMN_ORDINAL) &&
            !isfinite(c->imputed_value)) return GF_INVALID_ARGUMENT;
        if (c->width>SIZE_MAX-total) return GF_OVERFLOW;
        total+=c->width;
        switch (c->kind) {
        case GF_COLUMN_NUMBER:
        case GF_COLUMN_DURATION:
        case GF_COLUMN_MISSING_INDICATOR:
        case GF_COLUMN_BOOLEAN:
            if (c->width!=1) return GF_INVALID_ARGUMENT;
            break;
        case GF_COLUMN_PHONE:
        case GF_COLUMN_POSTAL: {
            const gf_dictionary *parts[3]={NULL,NULL,NULL}; size_t width=0,j;
            if (!c->encoder || c->impute_missing || c->impute_empty) return GF_INVALID_ARGUMENT;
            if (c->kind==GF_COLUMN_PHONE) {
                const gf_pipeline_phone *v=(const gf_pipeline_phone *)c->encoder;
                parts[0]=v->country; parts[1]=v->prefix;
            } else {
                const gf_pipeline_postal *v=(const gf_pipeline_postal *)c->encoder;
                parts[0]=v->code; parts[1]=v->region; parts[2]=v->area;
            }
            for (j=0;j<3;++j) if (parts[j]) {
                if (parts[j]->mode!=GF_DICTIONARY_WHOLE || parts[j]->count>SIZE_MAX-width) return GF_INVALID_ARGUMENT;
                width+=parts[j]->count;
            }
            if (!width || c->width!=width) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_URL: {
            const gf_pipeline_url *url=(const gf_pipeline_url *)c->encoder;
            const gf_dictionary *parts[3]; size_t width=2,j;
            if (!url || c->impute_missing || c->impute_empty) return GF_INVALID_ARGUMENT;
            parts[0]=url->host; parts[1]=url->tld; parts[2]=url->path;
            for (j=0;j<3;++j) if (parts[j]) {
                if (parts[j]->mode!=GF_DICTIONARY_WHOLE || parts[j]->count>SIZE_MAX-width) return GF_INVALID_ARGUMENT;
                width+=parts[j]->count;
            }
            if (c->width!=width) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_EMAIL: {
            const gf_pipeline_email *email=(const gf_pipeline_email *)c->encoder; size_t width=1;
            if (!email || c->impute_missing || c->impute_empty) return GF_INVALID_ARGUMENT;
            if (email->domain) {
                if (email->domain->mode!=GF_DICTIONARY_WHOLE || email->domain->count>SIZE_MAX-width) return GF_INVALID_ARGUMENT;
                width+=email->domain->count;
            }
            if (email->tld) {
                if (email->tld->mode!=GF_DICTIONARY_WHOLE || email->tld->count>SIZE_MAX-width) return GF_INVALID_ARGUMENT;
                width+=email->tld->count;
            }
            if (c->width!=width) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_IP: {
            const gf_pipeline_ip *ip=(const gf_pipeline_ip *)c->encoder;
            if (!ip || c->impute_missing || c->impute_empty ||
                (ip->network && ip->network->mode!=GF_DICTIONARY_WHOLE) ||
                (ip->network && ip->network->count>SIZE_MAX-2) ||
                c->width!=2+(ip->network?ip->network->count:0)) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_ORDINAL: {
            const gf_ordinal *o=(const gf_ordinal *)c->encoder;
            if (!o || !o->levels || !o->count || c->width!=1) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_COORDINATES: {
            const gf_pipeline_coordinates *v=(const gf_pipeline_coordinates *)c->encoder;
            if (c->width!=5 || ((c->impute_missing || c->impute_empty) && !v) ||
                (v && (!isfinite(v->latitude) || !isfinite(v->longitude) || v->latitude< -90 || v->latitude>90 ||
                       v->longitude< -180 || v->longitude>180))) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_VECTOR: {
            const gf_pipeline_vector *v=(const gf_pipeline_vector *)c->encoder; size_t j;
            if (!v || v->size<2 || v->size!=c->width || ((c->impute_missing || c->impute_empty) && !v->fills))
                return GF_INVALID_ARGUMENT;
            if (v->fills) for (j=0;j<v->size;++j) if (!isfinite(v->fills[j])) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_FORMATTED_NUMBER: {
            const gf_number_format *f=(const gf_number_format *)c->encoder;
            if (!f || c->width!=1 || (f->decimal!='.' && f->decimal!=',') ||
                f->family<GF_UNIT_NONE || f->family>GF_UNIT_SPEED || (!f->unit && f->unit_length)) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_DATETIME: {
            const gf_pipeline_datetime *d=(const gf_pipeline_datetime *)c->encoder;
            if (!d || d->format<GF_DATE_YMD_DASH || d->format>GF_DATE_UNIX_MILLISECONDS ||
                (d->include_date!=0 && d->include_date!=1) || (d->include_time!=0 && d->include_time!=1) ||
                (!d->include_date && !d->include_time) || (d->include_date && d->format==GF_TIME_HMS) ||
                !isfinite(d->origin) ||
                c->width!=(size_t)(d->include_date*9+d->include_time*3)) return GF_INVALID_ARGUMENT;
            break;
        }
        case GF_COLUMN_HASH: break;
        case GF_COLUMN_HASH_UTF8: break;
        case GF_COLUMN_DICTIONARY:
        case GF_COLUMN_DICTIONARY_UTF8:
            if (!c->encoder || ((const gf_dictionary *)c->encoder)->count!=c->width) return GF_INVALID_ARGUMENT;
            break;
        case GF_COLUMN_TFIDF:
        case GF_COLUMN_TFIDF_UTF8:
            if (!c->encoder || ((const gf_tfidf *)c->encoder)->count!=c->width) return GF_INVALID_ARGUMENT;
            break;
        case GF_COLUMN_NGRAMS:
        case GF_COLUMN_NGRAMS_UTF8:
            if (!c->encoder || ((const gf_ngrams *)c->encoder)->count!=c->width) return GF_INVALID_ARGUMENT;
            break;
        case GF_COLUMN_FLOAT_CATEGORY:
            if (!c->encoder || ((const gf_float_categories *)c->encoder)->dimensions!=1 ||
                ((const gf_float_categories *)c->encoder)->value_count!=c->width) return GF_INVALID_ARGUMENT;
            break;
        case GF_COLUMN_TAGS_UTF8:
            if (!c->encoder || ((const gf_tags *)c->encoder)->dictionary.count!=c->width) return GF_INVALID_ARGUMENT;
            break;
        }
    }
    if (total!=p->feature_count) return GF_DIMENSION_MISMATCH;
    if (total>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (p->offsets) for (i=0;i<total;++i)
        if (!isfinite(p->offsets[i]) || !isfinite(p->factors[i]) || p->factors[i]==0) return GF_INVALID_ARGUMENT;
    return GF_OK;
}
/* Split-format missing values have empty text parts; a whole-value
 * dictionary may itself contain the empty entry. */
static gf_status encode_empty_parts(const gf_dictionary *const *parts,size_t count,
                                     double *output,char *scratch,size_t scratch_count) {
    size_t i,offset=0;
    for (i=0;i<count;++i) if (parts[i]) {
        gf_status status=gf_dictionary_encode_utf8(parts[i],"",0,output+offset,parts[i]->count,scratch,scratch_count);
        if (status!=GF_OK) return status;
        offset+=parts[i]->count;
    }
    return GF_OK;
}
gf_status gf_pipeline_encode(const gf_pipeline *p,const gf_text_span *fields,size_t nf,
                              double *output,size_t no,char *scratch,size_t ns) {
    size_t i,pos=0; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!fields || !output || !scratch) return GF_INVALID_ARGUMENT;
    if (no!=p->feature_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<p->column_count;++i) {
        const gf_pipeline_column *c=&p->columns[i]; const char *text; size_t len;
        if (c->input_column>=nf) return GF_DIMENSION_MISMATCH;
        text=fields[c->input_column].data; len=fields[c->input_column].length;
        if (!text) return GF_INVALID_ARGUMENT;
        switch (c->kind) {
        case GF_COLUMN_NUMBER:
            status=parse_numeric(c,text,len,output+pos); if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_PHONE:
        case GF_COLUMN_POSTAL: {
            const gf_dictionary *dict[3]={NULL,NULL,NULL}; gf_text_span part[3];
            gf_phone_parts phone; gf_postal_parts postal; size_t j,offset=pos; int missing;
            status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            if (missing) {
                if (c->kind==GF_COLUMN_PHONE) {
                    const gf_pipeline_phone *config=(const gf_pipeline_phone *)c->encoder;
                    dict[0]=config->country; dict[1]=config->prefix;
                } else {
                    const gf_pipeline_postal *config=(const gf_pipeline_postal *)c->encoder;
                    dict[0]=config->code; dict[1]=config->region; dict[2]=config->area;
                }
                status=encode_empty_parts(dict,3,output+pos,scratch,ns); if (status!=GF_OK) return status;
                break;
            }
            if (c->kind==GF_COLUMN_PHONE) {
                const gf_pipeline_phone *config=(const gf_pipeline_phone *)c->encoder;
                status=gf_phone_parse(text,len,1,&phone); if (status!=GF_OK) return status;
                dict[0]=config->country; dict[1]=config->prefix;
                part[0].data=phone.country; part[0].length=phone.country_length;
                part[1].data=phone.prefix; part[1].length=phone.prefix_length;
            } else {
                const gf_pipeline_postal *config=(const gf_pipeline_postal *)c->encoder;
                status=gf_postal_parse(text,len,1,&postal); if (status!=GF_OK) return status;
                dict[0]=config->code; dict[1]=config->region; dict[2]=config->area;
                part[0].data=postal.code; part[0].length=postal.code_length;
                part[1].data=postal.code; part[1].length=1;
                part[2].data=postal.code; part[2].length=2;
            }
            for (j=0;j<3;++j) if (dict[j]) {
                status=gf_dictionary_encode_utf8(dict[j],part[j].data,part[j].length,
                                                   output+offset,dict[j]->count,scratch,ns);
                if (status!=GF_OK) return status;
                offset+=dict[j]->count;
            }
            break;
        }
        case GF_COLUMN_URL: {
            const gf_pipeline_url *config=(const gf_pipeline_url *)c->encoder;
            gf_url_parts url; size_t offset=pos+2; int missing;
            status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            if (missing) {
                const gf_dictionary *parts[3]={config->host,config->tld,config->path};
                output[pos]=0; output[pos+1]=0;
                status=encode_empty_parts(parts,3,output+pos+2,scratch,ns); if (status!=GF_OK) return status;
                break;
            }
            status=gf_url_parse(text,len,NULL,0,&url); if (status!=GF_OK) return status;
            output[pos]=(double)url.path_depth; output[pos+1]=url.https?1:0;
            if (config->host) {
                status=gf_dictionary_encode_utf8(config->host,url.host.data,url.host.length,
                                                   output+offset,config->host->count,scratch,ns);
                if (status!=GF_OK) return status;
                offset+=config->host->count;
            }
            if (config->tld) {
                status=gf_dictionary_encode_utf8(config->tld,url.tld.data,url.tld.length,
                                                   output+offset,config->tld->count,scratch,ns);
                if (status!=GF_OK) return status;
                offset+=config->tld->count;
            }
            if (config->path) {
                size_t path_length=url.first_path.length;
                if (path_length>ns) return GF_BUFFER_TOO_SMALL;
                status=gf_url_parse(text,len,scratch,path_length,&url); if (status!=GF_OK) return status;
                status=gf_dictionary_encode_utf8(config->path,url.first_path.data,path_length,output+offset,
                                                   config->path->count,scratch+path_length,ns-path_length);
                if (status!=GF_OK) return status;
            }
            break;
        }
        case GF_COLUMN_EMAIL: {
            const gf_pipeline_email *config=(const gf_pipeline_email *)c->encoder;
            gf_email_parts email; size_t offset=pos+1; int missing;
            status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            if (missing) {
                const gf_dictionary *parts[2]={config->domain,config->tld}; output[pos]=0;
                status=encode_empty_parts(parts,2,output+pos+1,scratch,ns); if (status!=GF_OK) return status;
                break;
            }
            status=gf_email_parse(text,len,&email); if (status!=GF_OK) return status;
            output[pos]=email.freemail?1:0;
            if (config->domain) {
                status=gf_dictionary_encode_utf8(config->domain,email.domain.data,email.domain.length,
                                                   output+offset,config->domain->count,scratch,ns);
                if (status!=GF_OK) return status;
                offset+=config->domain->count;
            }
            if (config->tld) {
                status=gf_dictionary_encode_utf8(config->tld,email.tld.data,email.tld.length,
                                                   output+offset,config->tld->count,scratch,ns);
                if (status!=GF_OK) return status;
            }
            break;
        }
        case GF_COLUMN_IP: {
            const gf_pipeline_ip *config=(const gf_pipeline_ip *)c->encoder;
            gf_ip_address address; char network[64]; size_t network_length; int missing;
            status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            if (missing) {
                const gf_dictionary *parts[1]={config->network}; output[pos]=0; output[pos+1]=0;
                status=encode_empty_parts(parts,1,output+pos+2,scratch,ns); if (status!=GF_OK) return status;
                break;
            }
            status=gf_ip_parse(text,len,&address); if (status!=GF_OK) return status;
            output[pos]=address.ipv6?1:0; output[pos+1]=address.private_address?1:0;
            if (config->network) {
                status=gf_ip_network(&address,network,sizeof network,&network_length); if (status!=GF_OK) return status;
                status=gf_dictionary_encode_utf8(config->network,network,network_length,output+pos+2,
                                                   config->network->count,scratch,ns);
                if (status!=GF_OK) return status;
            }
            break;
        }
        case GF_COLUMN_ORDINAL: {
            int missing=0; size_t begin=0,end=len,index;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty)) output[pos]=c->imputed_value;
            else {
                status=gf_ordinal_encode((const gf_ordinal *)c->encoder,text,len,scratch,ns,&index);
                if (status!=GF_OK) return status;
                output[pos]=(double)index;
            }
            break;
        }
        case GF_COLUMN_COORDINATES: {
            const gf_pipeline_coordinates *v=(const gf_pipeline_coordinates *)c->encoder;
            double latitude,longitude; int missing=0,marked; size_t begin=0,end=len;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty)) { latitude=v->latitude; longitude=v->longitude; }
            else { status=gf_parse_coordinates(text,len,&latitude,&longitude,&marked); if (status!=GF_OK) return status; }
            status=gf_encode_coordinates(latitude,longitude,output+pos,c->width); if (status!=GF_OK) return status;
            break;
        }
        case GF_COLUMN_VECTOR: {
            const gf_pipeline_vector *v=(const gf_pipeline_vector *)c->encoder;
            int missing=0; size_t begin=0,end=len,n=0,j;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty)) for (j=0;j<v->size;++j) output[pos+j]=v->fills[j];
            else {
                status=gf_parse_vector(text,len,output+pos,v->size,&n); if (status!=GF_OK) return status;
                if (n!=v->size) return GF_DIMENSION_MISMATCH;
            }
            break;
        }
        case GF_COLUMN_FORMATTED_NUMBER: {
            int missing=0; size_t begin=0,end=len;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty)) output[pos]=c->imputed_value;
            else {
                status=gf_parse_formatted_number(text,len,(const gf_number_format *)c->encoder,output+pos);
                if (status!=GF_OK) return status;
            }
            break;
        }
        case GF_COLUMN_DURATION: {
            int missing=0; size_t begin=0,end=len;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty)) output[pos]=c->imputed_value;
            else { status=gf_duration_parse(text,len,output+pos); if (status!=GF_OK) return status; }
            break;
        }
        case GF_COLUMN_DATETIME: {
            const gf_pipeline_datetime *d=(const gf_pipeline_datetime *)c->encoder; gf_datetime value;
            int missing=0; size_t begin=0,end=len;
            if (c->impute_missing) {
                status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            }
            while (begin<end && space((unsigned char)text[begin])) ++begin;
            while (end>begin && space((unsigned char)text[end-1])) --end;
            if (missing || (begin==end && c->impute_empty))
                status=gf_datetime_from_seconds(c->imputed_value,d->include_date,d->include_time,&value);
            else status=gf_datetime_parse(text,len,d->format,&value);
            if (status!=GF_OK) return status;
            status=gf_datetime_features(&value,d->origin,d->include_date,d->include_time,output+pos,c->width);
            if (status!=GF_OK) return status;
            break;
        }
        case GF_COLUMN_BOOLEAN:
            status=parse_boolean(c,text,len,output+pos); if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_MISSING_INDICATOR: {
            int missing; status=gf_text_is_missing_utf8(text,len,&missing); if (status!=GF_OK) return status;
            output[pos]=missing?1:0; break;
        }
        case GF_COLUMN_HASH:
            status=gf_hashing_encode_ascii(text,len,output+pos,c->width); if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_HASH_UTF8:
            status=gf_hashing_encode_utf8(text,len,output+pos,c->width); if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_DICTIONARY:
            status=gf_dictionary_encode_ascii((const gf_dictionary *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_DICTIONARY_UTF8:
            status=gf_dictionary_encode_utf8((const gf_dictionary *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_TFIDF:
            status=gf_tfidf_encode_ascii((const gf_tfidf *)c->encoder,text,len,output+pos,c->width);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_TFIDF_UTF8:
            status=gf_tfidf_encode_utf8((const gf_tfidf *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_NGRAMS:
            status=gf_ngrams_encode_ascii((const gf_ngrams *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_NGRAMS_UTF8:
            status=gf_ngrams_encode_utf8((const gf_ngrams *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_TAGS_UTF8:
            status=gf_tags_encode_utf8((const gf_tags *)c->encoder,text,len,output+pos,c->width,scratch,ns);
            if (status!=GF_OK) return status;
            break;
        case GF_COLUMN_FLOAT_CATEGORY: {
            double value;
            status=parse_numeric(c,text,len,&value); if (status!=GF_OK) return status;
            status=gf_float_categories_encode((const gf_float_categories *)c->encoder,&value,1,output+pos,c->width);
            if (status!=GF_OK) return status;
            break;
        }
        }
        pos+=c->width;
    }
    if (p->offsets) for (i=0;i<no;++i) {
        output[i]=(output[i]-p->offsets[i])*p->factors[i];
        if (!isfinite(output[i])) return GF_OVERFLOW;
    }
    return GF_OK;
}
gf_status gf_pipeline_dense_predict(const gf_pipeline *p,const gf_dense_network *network,
                                     const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                     char *text_scratch,size_t text_capacity,double *output,size_t no,
                                     double *network_scratch,size_t network_capacity) {
    size_t predict,train; gf_status status;
    status=gf_pipeline_validate(p); if (status!=GF_OK) return status;
    status=gf_dense_requirements(network,&predict,&train); if (status!=GF_OK) return status;
    (void)train;
    if (p->feature_count!=network->layers[0].inputs) return GF_DIMENSION_MISMATCH;
    if (capacity<p->feature_count || network_capacity<predict) return GF_BUFFER_TOO_SMALL;
    status=gf_pipeline_encode(p,fields,nf,features,p->feature_count,text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    return gf_dense_predict(network,features,p->feature_count,output,no,network_scratch,network_capacity);
}
gf_status gf_pipeline_batch_network_predict(const gf_pipeline *p,const gf_batch_network *network,
                                             const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                             char *text_scratch,size_t text_capacity,double *output,size_t no,
                                             double *network_scratch,size_t network_capacity) {
    size_t needed; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    status=gf_batch_network_predict_workspace(network,&needed); if (status!=GF_OK) return status;
    if (p->feature_count!=network->network->layers[0].inputs) return GF_DIMENSION_MISMATCH;
    if (capacity<p->feature_count || network_capacity<needed) return GF_BUFFER_TOO_SMALL;
    status=gf_pipeline_encode(p,fields,nf,features,p->feature_count,text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    return gf_batch_network_predict(network,features,p->feature_count,output,no,network_scratch,network_capacity);
}
static gf_status prepare(const gf_pipeline *p,const gf_text_span *fields,size_t nf,
                         double *features,size_t capacity,char *scratch,size_t ns) {
    gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (capacity<p->feature_count) return GF_BUFFER_TOO_SMALL;
    return gf_pipeline_encode(p,fields,nf,features,p->feature_count,scratch,ns);
}
gf_status gf_pipeline_network32_predict(const gf_pipeline *p,const gf_network32 *network,
                                         const gf_text_span *fields,size_t nf,
                                         double *features,size_t capacity,char *scratch,size_t ns,
                                         float *float_input,size_t float_capacity,float *output,size_t no,
                                         float *network_scratch,size_t network_capacity) {
    size_t i; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!network || !float_input) return GF_INVALID_ARGUMENT;
    if (p->feature_count!=network->inputs) return GF_DIMENSION_MISMATCH;
    if (capacity<p->feature_count || float_capacity<p->feature_count || network_capacity<network->scratch_floats)
        return GF_BUFFER_TOO_SMALL;
    status=prepare(p,fields,nf,features,capacity,scratch,ns); if (status!=GF_OK) return status;
    for (i=0;i<p->feature_count;++i) {
        if (!isfinite(features[i]) || fabs(features[i])>FLT_MAX) return GF_OVERFLOW;
        float_input[i]=(float)features[i];
    }
    return gf_network32_predict(network,float_input,p->feature_count,output,no,network_scratch,network_capacity);
}
gf_status gf_pipeline_linear_predict(const gf_pipeline *p,const double *weights,double bias,
                                      const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                      char *scratch,size_t ns,double *result) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_linear_predict(weights,p->feature_count,bias,features,p->feature_count,result);
}
gf_status gf_pipeline_logistic_probabilities(const gf_pipeline *p,const double *weights,
                                              const double *biases,size_t classes,
                                              const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                              char *scratch,size_t ns,double *probabilities,size_t np) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_logistic_probabilities(weights,biases,classes,p->feature_count,features,p->feature_count,probabilities,np);
}
gf_status gf_pipeline_gbdt_scores(const gf_pipeline *p,const gf_gbdt *model,
                                   const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                   char *scratch,size_t ns,double *scores,size_t count) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_gbdt_scores(model,features,p->feature_count,scores,count);
}
gf_status gf_pipeline_gbdt_probabilities(const gf_pipeline *p,const gf_gbdt *model,
                                          const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                          char *scratch,size_t ns,double *probabilities,size_t count) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_gbdt_probabilities(model,features,p->feature_count,probabilities,count);
}

gf_status gf_pipeline_hoeffding_tree_predict(const gf_pipeline *p,const gf_hoeffding_tree *tree,
                                               const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                               char *scratch,size_t ns,double *output,size_t count) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_hoeffding_tree_predict(tree,features,p->feature_count,output,count);
}
gf_status gf_pipeline_hoeffding_forest_predict(const gf_pipeline *p,const gf_hoeffding_forest *forest,
                                                 const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                                 char *scratch,size_t ns,double *output,size_t count,
                                                 double *model_scratch,size_t model_capacity) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_hoeffding_forest_predict(forest,features,p->feature_count,output,count,model_scratch,model_capacity);
}

gf_status gf_pipeline_dense_interval(const gf_pipeline *p,const gf_dense_network *network,
                                      const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                      char *scratch,size_t ns,double offset,double factor,gf_prediction_interval *out,
                                      double *network_scratch,size_t network_capacity) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_dense_interval_predict(network,features,p->feature_count,offset,factor,out,network_scratch,network_capacity);
}
gf_status gf_pipeline_gbdt_interval(const gf_pipeline *p,const gf_gbdt *point,const gf_gbdt *low,const gf_gbdt *high,
                                     const gf_text_span *fields,size_t nf,double *features,size_t capacity,
                                     char *scratch,size_t ns,gf_prediction_interval *out) {
    gf_status status=prepare(p,fields,nf,features,capacity,scratch,ns);
    if (status!=GF_OK) return status;
    return gf_gbdt_interval_predict(point,low,high,features,p->feature_count,out);
}

gf_status gf_pipeline_encode_records(const gf_pipeline *p,const gf_text_span *records,size_t record_count,
                                       size_t fields_per_record,const size_t *indices,size_t selected,
                                       double *output,size_t output_count,char *scratch,size_t scratch_count) {
    size_t i; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!records || !fields_per_record || !output || !scratch) return GF_INVALID_ARGUMENT;
    if (record_count>SIZE_MAX/fields_per_record || selected>SIZE_MAX/p->feature_count ||
        record_count*fields_per_record>SIZE_MAX/sizeof(*records) ||
        selected*p->feature_count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (output_count!=selected*p->feature_count) return GF_DIMENSION_MISMATCH;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        if (row>=record_count) return GF_DIMENSION_MISMATCH;
        status=gf_pipeline_encode(p,records+row*fields_per_record,fields_per_record,
                                   output+i*p->feature_count,p->feature_count,scratch,scratch_count);
        if (status!=GF_OK) return status;
    }
    return GF_OK;
}
gf_status gf_pipeline_fit_scaler(const gf_pipeline *p,const gf_text_span *records,size_t record_count,
                                  size_t fields_per_record,const size_t *indices,size_t selected,gf_scale_method method,
                                  double *matrix,size_t matrix_capacity,double *offsets,double *factors,
                                  size_t scaler_capacity,char *scratch,size_t scratch_count) {
    size_t count; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (p->offsets || !selected || !offsets || !factors || !matrix) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/p->feature_count) return GF_OVERFLOW;
    count=selected*p->feature_count;
    if (matrix_capacity<count || scaler_capacity<p->feature_count) return GF_BUFFER_TOO_SMALL;
    status=gf_pipeline_encode_records(p,records,record_count,fields_per_record,indices,selected,
                                       matrix,count,scratch,scratch_count);
    if (status!=GF_OK) return status;
    return gf_scaler_fit(matrix,selected,p->feature_count,method,offsets,factors);
}

gf_status gf_pipeline_prepare_training(const gf_pipeline *p,const gf_text_span *records,
                                        size_t record_count,size_t fields,const size_t *indices,size_t selected,
                                        const double *targets,size_t target_values,size_t target_width,
                                        const double *weights,size_t weight_count,double *matrix,size_t matrix_capacity,
                                        double *out_targets,size_t out_target_capacity,double *out_weights,
                                        size_t out_weight_capacity,char *text_scratch,size_t text_capacity) {
    size_t i,j,matrix_values,out_values,all_values; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!records || !fields || !selected || !target_width || !targets || !matrix || !out_targets || !text_scratch ||
        (!weights && weight_count) || (weights && !out_weights))
        return GF_INVALID_ARGUMENT;
    if (record_count>SIZE_MAX/target_width || selected>SIZE_MAX/target_width || selected>SIZE_MAX/p->feature_count)
        return GF_OVERFLOW;
    all_values=record_count*target_width; out_values=selected*target_width; matrix_values=selected*p->feature_count;
    if (all_values>SIZE_MAX/sizeof(double) || out_values>SIZE_MAX/sizeof(double) || matrix_values>SIZE_MAX/sizeof(double))
        return GF_OVERFLOW;
    if (target_values!=all_values || (weights && weight_count!=record_count)) return GF_DIMENSION_MISMATCH;
    if (matrix_capacity<matrix_values || out_target_capacity<out_values || (weights && out_weight_capacity<selected))
        return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        if (row>=record_count) return GF_DIMENSION_MISMATCH;
        for (j=0;j<target_width;++j) if (!isfinite(targets[row*target_width+j])) return GF_INVALID_ARGUMENT;
        if (weights && (!isfinite(weights[row]) || weights[row]<0)) return GF_INVALID_ARGUMENT;
    }
    status=gf_pipeline_encode_records(p,records,record_count,fields,indices,selected,matrix,matrix_values,
                                       text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        memcpy(out_targets+i*target_width,targets+row*target_width,target_width*sizeof(double));
        if (weights) out_weights[i]=weights[row];
    }
    return GF_OK;
}
gf_status gf_pipeline_linear_fit(const gf_pipeline *p,const gf_text_span *records,size_t record_count,size_t fields,
                                  const size_t *indices,size_t selected,const double *targets,size_t target_count,
                                  const double *weights,size_t weight_count,double l2,double *matrix,size_t matrix_capacity,
                                  double *selected_targets,size_t selected_target_capacity,double *selected_weights,
                                  size_t selected_weight_capacity,double *coefficients,double *bias,
                                  double *fit_scratch,size_t fit_scratch_count,char *text_scratch,size_t text_capacity) {
    gf_status status;
    if (!coefficients || !bias || !fit_scratch) return GF_INVALID_ARGUMENT;
    status=gf_pipeline_prepare_training(p,records,record_count,fields,indices,selected,targets,target_count,1,
                                         weights,weight_count,matrix,matrix_capacity,selected_targets,
                                         selected_target_capacity,selected_weights,selected_weight_capacity,
                                         text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    if (weights) return gf_linear_fit_weighted(matrix,selected*p->feature_count,selected_targets,selected,
                                                selected_weights,selected,selected,p->feature_count,l2,
                                                coefficients,bias,fit_scratch,fit_scratch_count);
    return gf_linear_fit(matrix,selected*p->feature_count,selected_targets,selected,selected,p->feature_count,l2,
                          coefficients,bias,fit_scratch,fit_scratch_count);
}
gf_status gf_pipeline_logistic_fit(const gf_pipeline *p,const gf_text_span *records,size_t record_count,size_t fields,
                                    const size_t *indices,size_t selected,const size_t *targets,size_t target_count,
                                    size_t classes,const double *weights,size_t weight_count,const gf_logistic_config *config,
                                    double *matrix,size_t matrix_capacity,size_t *selected_targets,size_t target_capacity,
                                    double *selected_weights,size_t selected_weight_capacity,double *coefficients,
                                    double *biases,gf_logistic_report *report,double *fit_scratch,size_t fit_scratch_count,
                                    char *text_scratch,size_t text_capacity) {
    size_t i,matrix_values; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!records || !fields || !selected || classes<2 || !targets || !matrix || !selected_targets || !coefficients ||
        !biases || !report || !fit_scratch || !text_scratch || (!weights && weight_count) ||
        (weights && !selected_weights)) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/p->feature_count || selected*p->feature_count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    if (target_count!=record_count || (weights && weight_count!=record_count)) return GF_DIMENSION_MISMATCH;
    matrix_values=selected*p->feature_count;
    if (matrix_capacity<matrix_values || target_capacity<selected || (weights && selected_weight_capacity<selected))
        return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        if (row>=record_count || targets[row]>=classes) return GF_DIMENSION_MISMATCH;
        if (weights && (!isfinite(weights[row]) || weights[row]<0)) return GF_INVALID_ARGUMENT;
    }
    status=gf_pipeline_encode_records(p,records,record_count,fields,indices,selected,matrix,matrix_values,
                                       text_scratch,text_capacity);
    if (status!=GF_OK) return status;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i;
        selected_targets[i]=targets[row]; if (weights) selected_weights[i]=weights[row];
    }
    return gf_logistic_fit(matrix,selected_targets,weights?selected_weights:NULL,selected,p->feature_count,classes,
                            config,coefficients,biases,report,fit_scratch,fit_scratch_count);
}
static size_t numeric_width(const gf_pipeline_column *column) {
    switch (column->kind) {
    case GF_COLUMN_NUMBER: case GF_COLUMN_MISSING_INDICATOR: case GF_COLUMN_BOOLEAN:
    case GF_COLUMN_DATETIME: case GF_COLUMN_DURATION: case GF_COLUMN_FORMATTED_NUMBER:
    case GF_COLUMN_VECTOR: case GF_COLUMN_COORDINATES: case GF_COLUMN_ORDINAL:
        return column->width;
    case GF_COLUMN_IP: case GF_COLUMN_URL: return 2;
    case GF_COLUMN_EMAIL: return 1;
    default: return 0;
    }
}
gf_status gf_pipeline_fit_numeric_scaler(const gf_pipeline *p,const gf_text_span *records,size_t record_count,
                                          size_t fields,const size_t *indices,size_t selected,gf_scale_method method,
                                          double *matrix,size_t matrix_capacity,double *offsets,double *factors,
                                          size_t scaler_capacity,char *scratch,size_t scratch_capacity) {
    size_t i,j,k,pos=0,values; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (p->offsets || !selected || !offsets || !factors || !matrix ||
        (method!=GF_STANDARDIZE && method!=GF_MIN_MAX)) return GF_INVALID_ARGUMENT;
    if (selected>SIZE_MAX/p->feature_count || selected*p->feature_count>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    values=selected*p->feature_count;
    if (matrix_capacity<values || scaler_capacity<p->feature_count) return GF_BUFFER_TOO_SMALL;
    status=gf_pipeline_encode_records(p,records,record_count,fields,indices,selected,matrix,values,scratch,scratch_capacity);
    if (status!=GF_OK) return status;
    for (i=0;i<p->column_count;++i) {
        const gf_pipeline_column *column=&p->columns[i]; size_t numeric=numeric_width(column);
        for (j=0;j<numeric;++j) {
            double offset=method==GF_STANDARDIZE?0:matrix[pos+j];
            double sum=method==GF_STANDARDIZE?0:matrix[pos+j],spread;
            for (k=0;k<selected;++k) {
                double x=matrix[k*p->feature_count+pos+j];
                if (!isfinite(x)) return GF_INVALID_ARGUMENT;
                if (method==GF_STANDARDIZE) {
                    double delta=x-offset; offset+=delta/(double)(k+1); sum+=delta*(x-offset);
                } else { if (x<offset) offset=x; if (x>sum) sum=x; }
            }
            spread=method==GF_STANDARDIZE?sqrt(sum/(double)selected):sum-offset;
            if (!isfinite(offset) || !isfinite(spread)) return GF_OVERFLOW;
            offsets[pos+j]=offset; factors[pos+j]=spread==0?1:1/spread;
            if (!isfinite(factors[pos+j])) return GF_OVERFLOW;
        }
        for (j=numeric;j<column->width;++j) { offsets[pos+j]=0; factors[pos+j]=1; }
        pos+=column->width;
    }
    return GF_OK;
}
gf_status gf_pipeline_reference_order(const gf_pipeline *p,size_t *permutation,size_t capacity) {
    size_t i,j,pos=0,numeric_count=0,numeric_pos=0,text_pos; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!permutation) return GF_INVALID_ARGUMENT;
    if (capacity<p->feature_count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<p->column_count;++i) numeric_count+=numeric_width(&p->columns[i]);
    text_pos=numeric_count;
    for (i=0;i<p->column_count;++i) {
        size_t numeric=numeric_width(&p->columns[i]);
        for (j=0;j<numeric;++j) permutation[numeric_pos++]=pos+j;
        for (;j<p->columns[i].width;++j) permutation[text_pos++]=pos+j;
        pos+=p->columns[i].width;
    }
    return GF_OK;
}
gf_status gf_pipeline_encode_reference(const gf_pipeline *p,const gf_text_span *fields,size_t field_count,
                                         const size_t *permutation,size_t permutation_count,double *positional,
                                         size_t positional_count,double *output,size_t output_count,
                                         char *scratch,size_t scratch_capacity) {
    size_t i,j; gf_status status=gf_pipeline_validate(p);
    if (status!=GF_OK) return status;
    if (!permutation || !positional || !output || positional==output) return GF_INVALID_ARGUMENT;
    if (permutation_count!=p->feature_count || positional_count<p->feature_count || output_count!=p->feature_count)
        return GF_DIMENSION_MISMATCH;
    for (i=0;i<permutation_count;++i) {
        if (permutation[i]>=p->feature_count) return GF_INVALID_ARGUMENT;
        for (j=0;j<i;++j) if (permutation[i]==permutation[j]) return GF_INVALID_ARGUMENT;
    }
    status=gf_pipeline_encode(p,fields,field_count,positional,p->feature_count,scratch,scratch_capacity);
    if (status!=GF_OK) return status;
    for (i=0;i<p->feature_count;++i) output[i]=positional[permutation[i]];
    return GF_OK;
}
gf_status gf_pipeline_dense_fit(const gf_pipeline *p,gf_dense_network *network,const gf_text_span *records,
                                 size_t record_count,size_t fields,const size_t *training,size_t training_count,
                                 const size_t *validation,size_t validation_count,const double *targets,
                                 size_t target_values,const double *weights,size_t weight_count,
                                 const gf_fit_config *config,gf_optimizer *optimizer,const gf_fit_hooks *hooks,
                                 gf_fit_report *report,gf_pipeline_dense_storage *s) {
    size_t i,j,pred,train,outputs; gf_status status;
    if (!p || !network || !records || !training_count || (validation_count && !validation) ||
        !targets || !config || !optimizer || !report || !s) return GF_INVALID_ARGUMENT;
    status=gf_dense_requirements(network,&pred,&train); if (status!=GF_OK) return status;
    status=gf_pipeline_validate(p); if (status!=GF_OK) return status;
    if (network->layers[0].inputs!=p->feature_count) return GF_DIMENSION_MISMATCH;
    outputs=network->layers[network->count-1].outputs;
    if (!training && training_count>record_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<validation_count;++i) {
        if (validation[i]>=record_count) return GF_DIMENSION_MISMATCH;
        for (j=0;j<training_count;++j) {
            size_t row=training?training[j]:j;
            if (row>=record_count || row==validation[i]) return GF_DIMENSION_MISMATCH;
        }
    }
    status=gf_pipeline_prepare_training(p,records,record_count,fields,training,training_count,targets,target_values,outputs,
                                         weights,weight_count,s->train_matrix,s->train_matrix_capacity,
                                         s->train_targets,s->train_target_capacity,s->train_weights,s->train_weight_capacity,
                                         s->text_scratch,s->text_capacity);
    if (status!=GF_OK) return status;
    if (validation_count) {
        status=gf_pipeline_prepare_training(p,records,record_count,fields,validation,validation_count,
                                             targets,target_values,outputs,weights,weight_count,
                                             s->validation_matrix,s->validation_matrix_capacity,
                                             s->validation_targets,s->validation_target_capacity,
                                             s->validation_weights,s->validation_weight_capacity,
                                             s->text_scratch,s->text_capacity);
        if (status!=GF_OK) return status;
    }
    if (weights) return gf_dense_fit_weighted(network,s->train_matrix,s->train_targets,s->train_weights,training_count,
                                               training_count,validation_count?s->validation_matrix:NULL,
                                               validation_count?s->validation_targets:NULL,
                                               validation_count?s->validation_weights:NULL,validation_count,
                                               validation_count,config,optimizer,hooks,report,s->fit_scratch,
                                               s->fit_scratch_count,s->fit_indices,s->fit_index_count,
                                               s->batch_weights,s->batch_weight_capacity);
    return gf_dense_fit_with_hooks(network,s->train_matrix,s->train_targets,training_count,
                                    validation_count?s->validation_matrix:NULL,
                                    validation_count?s->validation_targets:NULL,validation_count,config,optimizer,
                                    hooks,report,s->fit_scratch,s->fit_scratch_count,s->fit_indices,s->fit_index_count);
}
gf_status gf_record_bind_names(const gf_text_span *names,size_t name_count,const gf_named_field *record,
                                size_t record_count,gf_text_span *positional,size_t positional_capacity) {
    size_t i,j;
    if (!names || !name_count || (!record && record_count) || !positional) return GF_INVALID_ARGUMENT;
    if (name_count>SIZE_MAX/sizeof(*names) || record_count>SIZE_MAX/sizeof(*record)) return GF_OVERFLOW;
    if (positional_capacity<name_count) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<name_count;++i) {
        if (!names[i].data || !names[i].length) return GF_INVALID_ARGUMENT;
        for (j=0;j<i;++j) if (names[i].length==names[j].length &&
            !memcmp(names[i].data,names[j].data,names[i].length)) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<record_count;++i) {
        if (!record[i].name.data || !record[i].name.length || !record[i].value.data) return GF_INVALID_ARGUMENT;
        for (j=0;j<i;++j) if (record[i].name.length==record[j].name.length &&
            !memcmp(record[i].name.data,record[j].name.data,record[i].name.length)) return GF_INVALID_ARGUMENT;
    }
    for (i=0;i<name_count;++i) {
        positional[i].data=""; positional[i].length=0;
        for (j=0;j<record_count;++j) if (names[i].length==record[j].name.length &&
            !memcmp(names[i].data,record[j].name.data,names[i].length)) {
            positional[i]=record[j].value; break;
        }
    }
    return GF_OK;
}
gf_status gf_pipeline_encode_named(const gf_pipeline *p,const gf_text_span *names,size_t name_count,
                                    const gf_named_field *record,size_t record_count,gf_text_span *positional,
                                    size_t positional_capacity,double *output,size_t output_count,
                                    char *scratch,size_t scratch_capacity) {
    gf_status status=gf_record_bind_names(names,name_count,record,record_count,positional,positional_capacity);
    if (status!=GF_OK) return status;
    return gf_pipeline_encode(p,positional,name_count,output,output_count,scratch,scratch_capacity);
}
gf_status gf_pipeline_gbdt_fit(const gf_pipeline *p,gf_gbdt *model,const gf_text_span *records,
                                size_t record_count,size_t fields,const size_t *indices,size_t selected,
                                const double *targets,size_t target_count,const double *weights,size_t weight_count,
                                size_t classes,const gf_gbdt_train_config *config,gf_pipeline_gbdt_storage *s) {
    gf_status status;
    if (!p || !model || !config || !s || !s->base || !s->trees || !s->nodes || !s->fit_scratch ||
        !s->fit_indices || !s->frames) return GF_INVALID_ARGUMENT;
    status=gf_pipeline_prepare_training(p,records,record_count,fields,indices,selected,targets,target_count,1,
                                         weights,weight_count,s->matrix,s->matrix_capacity,s->targets,s->target_capacity,
                                         s->weights,s->weight_capacity,s->text_scratch,s->text_capacity);
    if (status!=GF_OK) return status;
    return gf_gbdt_train(model,s->matrix,s->targets,weights?s->weights:NULL,selected,p->feature_count,classes,config,
                          s->base,s->trees,s->tree_capacity,s->nodes,s->node_capacity,s->fit_scratch,s->fit_scratch_count,
                          s->fit_indices,s->fit_index_count,s->frames,s->frame_count);
}
