/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/parse.h"
#include <locale.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

gf_status gf_parse_float(const char *text, size_t length, double *value) {
    char copy[128],*end; double n; size_t i; const struct lconv *locale;
    if (!text || !value || !length) return GF_INVALID_ARGUMENT;
    if (length>=sizeof copy) return GF_OVERFLOW;
    locale=localeconv();
    if (!locale || !locale->decimal_point || strcmp(locale->decimal_point,".")) return GF_INVALID_ARGUMENT;
    for (i=0;i<length;++i) if ((text[i]|32)=='x') return GF_INVALID_FORMAT; /* hexadecimal */
    memcpy(copy,text,length); copy[length]='\0';
    n=strtod(copy,&end);
    if (end!=copy+length || end==copy || !isfinite(n)) return GF_INVALID_FORMAT;
    *value=n; return GF_OK;
}
static int space(unsigned char c) {
    return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f';
}
gf_status gf_csv_numeric_record(const char *scratch, size_t length,
                                 const gf_csv_field *fields, size_t count,
                                 size_t target_column, const unsigned char *ignored,
                                 double *features, size_t capacity,
                                 size_t *feature_count, gf_csv_field *target) {
    size_t i,n=0; gf_csv_field selected={0,0};
    if (!scratch || !fields || !count || target_column>=count || !features ||
        !feature_count || !target || (ignored && ignored[target_column])) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        size_t start=fields[i].offset, end;
        gf_status status;
        if (start>length || fields[i].length>length-start) return GF_INVALID_FORMAT;
        if (i!=target_column && ignored && ignored[i]) continue;
        end=start+fields[i].length;
        while (start<end && space((unsigned char)scratch[start])) ++start;
        while (end>start && space((unsigned char)scratch[end-1])) --end;
        if (start==end) return GF_INVALID_FORMAT;
        if (i==target_column) { selected.offset=start; selected.length=end-start; continue; }
        if (n==capacity) return GF_BUFFER_TOO_SMALL;
        status=gf_parse_float(scratch+start,end-start,&features[n]);
        if (status!=GF_OK) return status;
        ++n;
    }
    if (!n) return GF_DIMENSION_MISMATCH;
    *feature_count=n; *target=selected; return GF_OK;
}
gf_status gf_csv_numeric_reader_init(gf_csv_numeric_reader *reader, int has_header) {
    if (!reader || (has_header!=0 && has_header!=1)) return GF_INVALID_ARGUMENT;
    reader->position=0; reader->columns=0; reader->header_pending=has_header;
    return GF_OK;
}
gf_status gf_csv_numeric_next(gf_csv_numeric_reader *reader, const void *input, size_t length,
                              char delimiter, size_t target_column,
                              const unsigned char *ignored, size_t ignored_count,
                              char *scratch, size_t scratch_capacity,
                              gf_csv_field *fields, size_t field_capacity,
                              double *features, size_t feature_capacity,
                              size_t *feature_count, gf_csv_field *target) {
    size_t pos,columns,n; int pending; gf_status status;
    if (!reader || !input || !scratch || !fields || !features || !feature_count || !target ||
        (reader->header_pending!=0 && reader->header_pending!=1)) return GF_INVALID_ARGUMENT;
    pos=reader->position; columns=reader->columns; pending=reader->header_pending;
    if (pending) {
        status=gf_csv_next(input,length,&pos,delimiter,scratch,scratch_capacity,fields,field_capacity,&n);
        if (status==GF_END) return GF_INVALID_FORMAT;
        if (status!=GF_OK) return status;
        columns=n; pending=0;
    }
    status=gf_csv_next(input,length,&pos,delimiter,scratch,scratch_capacity,fields,field_capacity,&n);
    if (status==GF_END) {
        reader->position=pos; reader->columns=columns; reader->header_pending=pending;
        return GF_END;
    }
    if (status!=GF_OK) return status;
    if (columns && columns!=n) return GF_DIMENSION_MISMATCH;
    if (ignored && ignored_count<n) return GF_BUFFER_TOO_SMALL;
    if (target_column==SIZE_MAX) target_column=n-1;
    status=gf_csv_numeric_record(scratch,scratch_capacity,fields,n,target_column,ignored,
                                 features,feature_capacity,feature_count,target);
    if (status!=GF_OK) return status;
    reader->position=pos; reader->columns=n; reader->header_pending=0;
    return GF_OK;
}
gf_status gf_libsvm_parse_line(const char *line, size_t len, double *features,
                               size_t count, gf_csv_field *label) {
    size_t pos=0,begin,end,items=0; gf_csv_field result;
    if (!line || !features || !count || !label) return GF_INVALID_ARGUMENT;
    if (count>((size_t)1<<20) || count>SIZE_MAX/sizeof(*features)) return GF_OVERFLOW;
    while (pos<len && space((unsigned char)line[pos])) ++pos;
    if (pos==len || line[pos]=='#') return GF_END;
    begin=pos; while (pos<len && !space((unsigned char)line[pos])) ++pos;
    result.offset=begin; result.length=pos-begin;
    memset(features,0,count*sizeof(*features));
    while (pos<len) {
        size_t index=0,digits=0; double value; gf_status status;
        while (pos<len && space((unsigned char)line[pos])) ++pos;
        if (pos==len) break;
        if (line[pos]=='+') ++pos;
        while (pos<len && line[pos]>='0' && line[pos]<='9') {
            unsigned digit=(unsigned)(line[pos++]-'0');
            if (index>(((size_t)1<<20)-digit)/10) return GF_OVERFLOW;
            index=index*10+digit; ++digits;
        }
        if (!digits || !index || pos==len || line[pos++]!=':') return GF_INVALID_FORMAT;
        if (index>count) return GF_DIMENSION_MISMATCH;
        begin=pos; while (pos<len && !space((unsigned char)line[pos])) ++pos;
        end=pos; if (end==begin) return GF_INVALID_FORMAT;
        status=gf_parse_float(line+begin,end-begin,&value); if (status!=GF_OK) return status;
        features[index-1]=value; ++items;
    }
    if (!items) return GF_INVALID_FORMAT;
    *label=result; return GF_OK;
}

gf_status gf_dataset_from_csv(gf_dataset *dataset, gf_dataset_task task,
                               const void *input, size_t length,
                               const gf_csv_dataset_config *config,
                               gf_dataset_storage *storage) {
    gf_csv_numeric_reader reader; gf_dataset out; gf_status status;
    size_t rows=0,labels=0,bytes=0;
    if (!dataset || !input || !config || !storage || !config->features ||
        (task!=GF_DATA_REGRESSION && task!=GF_DATA_CLASSIFICATION) || !storage->inputs ||
        !storage->record_bytes || !storage->fields || !storage->row ||
        (task==GF_DATA_REGRESSION && !storage->values) ||
        (task==GF_DATA_CLASSIFICATION && (!storage->classes || !storage->labels || !storage->label_bytes)))
        return GF_INVALID_ARGUMENT;
    if (config->features>SIZE_MAX/sizeof(double) || storage->input_capacity>SIZE_MAX/sizeof(double) ||
        storage->value_capacity>SIZE_MAX/sizeof(double) || storage->class_capacity>SIZE_MAX/sizeof(size_t) ||
        storage->label_capacity>SIZE_MAX/sizeof(gf_csv_field)) return GF_OVERFLOW;
    if (storage->row_capacity<config->features) return GF_BUFFER_TOO_SMALL;
    status=gf_csv_numeric_reader_init(&reader,config->has_header); if (status!=GF_OK) return status;
    for (;;) {
        size_t count,label_index=0; double value=0; gf_csv_field target;
        status=gf_csv_numeric_next(&reader,input,length,config->delimiter,config->target_column,
            config->ignored,config->ignored_count,storage->record_bytes,storage->record_byte_capacity,
            storage->fields,storage->field_capacity,storage->row,storage->row_capacity,&count,&target);
        if (status==GF_END) break;
        if (status!=GF_OK) return status;
        if (count!=config->features) return GF_DIMENSION_MISMATCH;
        if (rows>=storage->input_capacity/config->features ||
            (task==GF_DATA_REGRESSION && rows>=storage->value_capacity) ||
            (task==GF_DATA_CLASSIFICATION && rows>=storage->class_capacity)) return GF_BUFFER_TOO_SMALL;
        if (task==GF_DATA_REGRESSION) {
            status=gf_parse_float(storage->record_bytes+target.offset,target.length,&value);
            if (status!=GF_OK) return status;
        } else {
            for (label_index=0;label_index<labels;++label_index) {
                gf_csv_field old=storage->labels[label_index];
                if (old.length==target.length && !memcmp(storage->label_bytes+old.offset,
                        storage->record_bytes+target.offset,target.length)) break;
            }
            if (label_index==labels) {
                if (labels==storage->label_capacity || target.length>storage->label_byte_capacity-bytes)
                    return GF_BUFFER_TOO_SMALL;
                memcpy(storage->label_bytes+bytes,storage->record_bytes+target.offset,target.length);
                storage->labels[labels].offset=bytes; storage->labels[labels].length=target.length;
                bytes+=target.length; ++labels;
            }
        }
        memcpy(storage->inputs+rows*config->features,storage->row,config->features*sizeof(double));
        if (task==GF_DATA_REGRESSION) storage->values[rows]=value; else storage->classes[rows]=label_index;
        ++rows;
    }
    out.task=task; out.rows=rows; out.features=config->features; out.label_count=labels;
    out.label_bytes_used=bytes; out.inputs=storage->inputs;
    out.values=task==GF_DATA_REGRESSION?storage->values:NULL;
    out.classes=task==GF_DATA_CLASSIFICATION?storage->classes:NULL;
    out.labels=task==GF_DATA_CLASSIFICATION?storage->labels:NULL;
    out.label_bytes=task==GF_DATA_CLASSIFICATION?storage->label_bytes:NULL;
    *dataset=out; return GF_OK;
}

gf_status gf_dataset_from_libsvm(gf_dataset *dataset, gf_dataset_task task,
                                  const void *input, size_t length, size_t features,
                                  gf_dataset_storage *storage) {
    const char *data=(const char *)input; size_t pos=0,rows=0,labels=0,bytes=0;
    gf_dataset out;
    if (!dataset || !input || !storage || !features ||
        (task!=GF_DATA_REGRESSION && task!=GF_DATA_CLASSIFICATION) || !storage->inputs || !storage->row ||
        (task==GF_DATA_REGRESSION && !storage->values) ||
        (task==GF_DATA_CLASSIFICATION && (!storage->classes || !storage->labels || !storage->label_bytes)))
        return GF_INVALID_ARGUMENT;
    if (features>SIZE_MAX/sizeof(double) || storage->input_capacity>SIZE_MAX/sizeof(double) ||
        storage->value_capacity>SIZE_MAX/sizeof(double) || storage->class_capacity>SIZE_MAX/sizeof(size_t) ||
        storage->label_capacity>SIZE_MAX/sizeof(gf_csv_field)) return GF_OVERFLOW;
    if (storage->row_capacity<features) return GF_BUFFER_TOO_SMALL;
    while (pos<length) {
        size_t start=pos,n,index=0; gf_csv_field label; double value=0; gf_status status;
        while (pos<length && data[pos]!='\n') ++pos;
        n=pos-start; if (pos<length) ++pos;
        status=gf_libsvm_parse_line(data+start,n,storage->row,features,&label);
        if (status==GF_END) continue;
        if (status!=GF_OK) return status;
        if (rows>=storage->input_capacity/features ||
            (task==GF_DATA_REGRESSION && rows>=storage->value_capacity) ||
            (task==GF_DATA_CLASSIFICATION && rows>=storage->class_capacity)) return GF_BUFFER_TOO_SMALL;
        if (task==GF_DATA_REGRESSION) {
            status=gf_parse_float(data+start+label.offset,label.length,&value); if (status!=GF_OK) return status;
        } else {
            for (index=0;index<labels;++index) {
                gf_csv_field old=storage->labels[index];
                if (old.length==label.length && !memcmp(storage->label_bytes+old.offset,
                        data+start+label.offset,label.length)) break;
            }
            if (index==labels) {
                if (labels==storage->label_capacity || label.length>storage->label_byte_capacity-bytes)
                    return GF_BUFFER_TOO_SMALL;
                memcpy(storage->label_bytes+bytes,data+start+label.offset,label.length);
                storage->labels[labels].offset=bytes; storage->labels[labels].length=label.length;
                bytes+=label.length; ++labels;
            }
        }
        memcpy(storage->inputs+rows*features,storage->row,features*sizeof(double));
        if (task==GF_DATA_REGRESSION) storage->values[rows]=value; else storage->classes[rows]=index;
        ++rows;
    }
    out.task=task; out.rows=rows; out.features=features; out.label_count=labels; out.label_bytes_used=bytes;
    out.inputs=storage->inputs; out.values=task==GF_DATA_REGRESSION?storage->values:NULL;
    out.classes=task==GF_DATA_CLASSIFICATION?storage->classes:NULL;
    out.labels=task==GF_DATA_CLASSIFICATION?storage->labels:NULL;
    out.label_bytes=task==GF_DATA_CLASSIFICATION?storage->label_bytes:NULL;
    *dataset=out; return GF_OK;
}

gf_status gf_dataset_one_hot(const gf_dataset *dataset,double *output,size_t count) {
    size_t i,total;
    if (!dataset || dataset->task!=GF_DATA_CLASSIFICATION || !dataset->classes ||
        dataset->label_count<2 || !output) return GF_INVALID_ARGUMENT;
    if (dataset->rows>SIZE_MAX/dataset->label_count) return GF_OVERFLOW;
    total=dataset->rows*dataset->label_count;
    if (total>SIZE_MAX/sizeof(*output)) return GF_OVERFLOW;
    if (count<total) return GF_BUFFER_TOO_SMALL;
    for (i=0;i<dataset->rows;++i) if (dataset->classes[i]>=dataset->label_count) return GF_INVALID_FORMAT;
    memset(output,0,total*sizeof(*output));
    for (i=0;i<dataset->rows;++i) output[i*dataset->label_count+dataset->classes[i]]=1;
    return GF_OK;
}

static gf_status header_find(const char *header,size_t length,const gf_csv_field *fields,size_t count,
                              const char *name,size_t name_length,size_t *column) {
    size_t i;
    if (!name && name_length) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        size_t begin=fields[i].offset,end;
        if (begin>length || fields[i].length>length-begin) return GF_INVALID_FORMAT;
        end=begin+fields[i].length;
        while (begin<end && space((unsigned char)header[begin])) ++begin;
        while (end>begin && space((unsigned char)header[end-1])) --end;
        if (end-begin==name_length && (!name_length || !memcmp(header+begin,name,name_length))) {
            *column=i; return GF_OK;
        }
    }
    return GF_INVALID_ARGUMENT;
}
gf_status gf_csv_header_layout(const char *header,size_t length,const gf_csv_field *fields,size_t count,
                                const char *target_name,size_t target_length,const gf_csv_name *ignored_names,
                                size_t ignored_count,unsigned char *mask,size_t mask_capacity,
                                size_t *target_column,size_t *feature_count) {
    size_t i,target,features=0; gf_status status;
    if (!header || !fields || !count || (!target_name && target_length) ||
        (!ignored_names && ignored_count) || !mask || !target_column || !feature_count) return GF_INVALID_ARGUMENT;
    if (count>SIZE_MAX/sizeof(*fields) || ignored_count>SIZE_MAX/sizeof(*ignored_names)) return GF_OVERFLOW;
    if (mask_capacity<count) return GF_BUFFER_TOO_SMALL;
    /* Validate every span even when no name lookup is necessary. */
    for (i=0;i<count;++i) if (fields[i].offset>length || fields[i].length>length-fields[i].offset)
        return GF_INVALID_FORMAT;
    target=count-1;
    if (target_length) { status=header_find(header,length,fields,count,target_name,target_length,&target); if (status!=GF_OK) return status; }
    memset(mask,0,count);
    for (i=0;i<ignored_count;++i) {
        size_t column;
        status=header_find(header,length,fields,count,ignored_names[i].data,ignored_names[i].length,&column);
        if (status!=GF_OK) return status;
        mask[column]=1;
    }
    if (mask[target]) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) if (i!=target && !mask[i]) ++features;
    if (!features) return GF_DIMENSION_MISMATCH;
    *target_column=target; *feature_count=features; return GF_OK;
}
gf_status gf_dataset_from_csv_named(gf_dataset *dataset,gf_dataset_task task,const void *input,size_t length,
                                     char delimiter,const char *target_name,size_t target_length,
                                     const gf_csv_name *ignored_names,size_t ignored_count,
                                     unsigned char *mask,size_t mask_capacity,gf_dataset_storage *storage) {
    size_t position=0,count=0,target,features; gf_csv_dataset_config config; gf_status status;
    if (!dataset || !input || !storage || !storage->record_bytes || !storage->fields || !mask) return GF_INVALID_ARGUMENT;
    status=gf_csv_next(input,length,&position,delimiter,storage->record_bytes,storage->record_byte_capacity,
                       storage->fields,storage->field_capacity,&count);
    if (status==GF_END) return GF_INVALID_FORMAT;
    if (status!=GF_OK) return status;
    status=gf_csv_header_layout(storage->record_bytes,storage->record_byte_capacity,storage->fields,count,
                                target_name,target_length,ignored_names,ignored_count,mask,mask_capacity,&target,&features);
    if (status!=GF_OK) return status;
    config.delimiter=delimiter; config.has_header=1; config.target_column=target;
    config.ignored=mask; config.ignored_count=count; config.features=features;
    return gf_dataset_from_csv(dataset,task,input,length,&config,storage);
}

gf_status gf_parse_vector(const char *text,size_t length,double *output,size_t capacity,size_t *count) {
    size_t start=0,end=length,p,n=0; int bracket=0,separated=0;
    if (!text || !count || (!output && capacity)) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    if (end-start>=2 && ((text[start]=='[' && text[end-1]==']') || (text[start]=='(' && text[end-1]==')'))) {
        bracket=1; ++start; --end;
    }
    for (p=start;p<end;++p) if (text[p]==',' || text[p]==';' || text[p]=='|') { separated=1; break; }
    if (!bracket && !separated) return GF_INVALID_FORMAT;
    p=start;
    while (p<end) {
        size_t begin,finish; double value; gf_status status;
        if (separated) while (p<end && (text[p]==',' || text[p]==';' || text[p]=='|')) ++p;
        else while (p<end && space((unsigned char)text[p])) ++p;
        if (p==end) break;
        begin=p;
        if (separated) while (p<end && text[p]!=',' && text[p]!=';' && text[p]!='|') ++p;
        else while (p<end && !space((unsigned char)text[p])) ++p;
        finish=p;
        while (begin<finish && space((unsigned char)text[begin])) ++begin;
        while (finish>begin && space((unsigned char)text[finish-1])) --finish;
        if (begin==finish) return GF_INVALID_FORMAT;
        status=gf_parse_float(text+begin,finish-begin,&value); if (status!=GF_OK) return status;
        if (output) { if (n>=capacity) return GF_BUFFER_TOO_SMALL; output[n]=value; }
        if (n==SIZE_MAX) return GF_OVERFLOW;
        ++n;
    }
    if (n<2) return GF_INVALID_FORMAT;
    *count=n; return GF_OK;
}

static gf_status coordinate_axis(const char *text,size_t start,size_t end,int longitude,int comma,
                                  double *output,int *marked) {
    char cleaned[128]; size_t p=start,n=0; int hemisphere=0; double value; gf_status status;
    while (p<end) {
        unsigned char c=(unsigned char)text[p++];
        if (space(c)) continue;
        if (c==0xc2 && p<end && (unsigned char)text[p]==0xb0) { ++p; *marked=1; continue; }
        if (n==sizeof cleaned) return GF_OVERFLOW;
        if (c>='a' && c<='z') c=(unsigned char)(c-'a'+'A');
        cleaned[n++]=(char)(comma && c==','?'.':c);
    }
    if (!n) return GF_INVALID_FORMAT;
    if ((!longitude && (cleaned[0]=='N' || cleaned[0]=='S')) ||
        (longitude && (cleaned[0]=='E' || cleaned[0]=='W' || cleaned[0]=='O'))) {
        hemisphere=cleaned[0]; memmove(cleaned,cleaned+1,--n); *marked=1;
    } else if ((!longitude && (cleaned[n-1]=='N' || cleaned[n-1]=='S')) ||
               (longitude && (cleaned[n-1]=='E' || cleaned[n-1]=='W' || cleaned[n-1]=='O'))) {
        hemisphere=cleaned[--n]; *marked=1;
    }
    if (!n) return GF_INVALID_FORMAT;
    status=gf_parse_float(cleaned,n,&value); if (status!=GF_OK) return status;
    if (hemisphere=='S' || hemisphere=='W') { if (value<0) return GF_INVALID_FORMAT; value=-value; }
    *output=value; return GF_OK;
}
gf_status gf_parse_coordinates(const char *text,size_t length,double *latitude,double *longitude,int *marked) {
    size_t start=0,end=length,i,commas=0,semis=0,separator=0,parts[8],n=0; int m=0; double lat,lon; gf_status status;
    if (!text || !latitude || !longitude || !marked) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    if (end-start>=2 && ((text[start]=='(' && text[end-1]==')') || (text[start]=='[' && text[end-1]==']'))) { ++start; --end; }
    for (i=start;i<end;++i) { if (text[i]==';') { ++semis; separator=i; } if (text[i]==',') ++commas; }
    if (semis) {
        if (semis!=1) return GF_INVALID_FORMAT;
        parts[0]=start; parts[1]=separator; parts[2]=separator+1; parts[3]=end;
    } else if (commas==1) {
        for (i=start;i<end && text[i]!=',';++i) {}
        parts[0]=start; parts[1]=i; parts[2]=i+1; parts[3]=end;
    } else {
        i=start;
        while (i<end) {
            while (i<end && space((unsigned char)text[i])) ++i;
            if (i==end) break;
            if (n==4) return GF_INVALID_FORMAT;
            parts[2*n]=i; while (i<end && !space((unsigned char)text[i])) ++i;
            parts[2*n+1]=i; ++n;
        }
        if (n==4) { parts[1]=parts[3]; parts[2]=parts[4]; parts[3]=parts[7]; }
        else if (n!=2) return GF_INVALID_FORMAT;
    }
    status=coordinate_axis(text,parts[0],parts[1],0,semis!=0,&lat,&m); if (status!=GF_OK) return status;
    status=coordinate_axis(text,parts[2],parts[3],1,semis!=0,&lon,&m); if (status!=GF_OK) return status;
    if (lat< -90 || lat>90 || lon< -180 || lon>180) return GF_INVALID_FORMAT;
    *latitude=lat; *longitude=lon; *marked=m; return GF_OK;
}
gf_status gf_encode_coordinates(double latitude,double longitude,double *output,size_t count) {
    double lat,lon;
    if (!output || !isfinite(latitude) || !isfinite(longitude) || latitude< -90 || latitude>90 ||
        longitude< -180 || longitude>180) return GF_INVALID_ARGUMENT;
    if (count!=5) return GF_DIMENSION_MISMATCH;
    lat=latitude*(3.14159265358979323846/180); lon=longitude*(3.14159265358979323846/180);
    output[0]=latitude; output[1]=longitude; output[2]=cos(lat)*cos(lon); output[3]=cos(lat)*sin(lon); output[4]=sin(lat);
    return GF_OK;
}
