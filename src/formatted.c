/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/formatted.h"
#include <math.h>
#include <string.h>

typedef struct { const char *name; gf_unit_family family; double factor; } unit_entry;
static const unit_entry units[]={
 {"mg",GF_UNIT_MASS,.001},{"g",GF_UNIT_MASS,1},{"kg",GF_UNIT_MASS,1000},{"t",GF_UNIT_MASS,1e6},
 {"lb",GF_UNIT_MASS,453.59237},{"lbs",GF_UNIT_MASS,453.59237},{"oz",GF_UNIT_MASS,28.349523125},
 {"mm",GF_UNIT_LENGTH,.001},{"cm",GF_UNIT_LENGTH,.01},{"m",GF_UNIT_LENGTH,1},{"km",GF_UNIT_LENGTH,1000},
 {"in",GF_UNIT_LENGTH,.0254},{"ft",GF_UNIT_LENGTH,.3048},{"mi",GF_UNIT_LENGTH,1609.344},
 {"ml",GF_UNIT_VOLUME,.001},{"cl",GF_UNIT_VOLUME,.01},{"l",GF_UNIT_VOLUME,1},
 {"kb",GF_UNIT_DATA,1e3},{"mb",GF_UNIT_DATA,1e6},{"gb",GF_UNIT_DATA,1e9},{"tb",GF_UNIT_DATA,1e12},
 {"kib",GF_UNIT_DATA,1024},{"mib",GF_UNIT_DATA,1048576},{"gib",GF_UNIT_DATA,1073741824},{"tib",GF_UNIT_DATA,1099511627776.0},
 {"w",GF_UNIT_POWER,1},{"kw",GF_UNIT_POWER,1e3},{"mw",GF_UNIT_POWER,1e6},
 {"wh",GF_UNIT_ENERGY,1},{"kwh",GF_UNIT_ENERGY,1e3},{"mwh",GF_UNIT_ENERGY,1e6},
 {"mv",GF_UNIT_VOLTAGE,.001},{"v",GF_UNIT_VOLTAGE,1},{"kv",GF_UNIT_VOLTAGE,1e3},
 {"ma",GF_UNIT_CURRENT,.001},{"a",GF_UNIT_CURRENT,1},
 {"hz",GF_UNIT_FREQUENCY,1},{"khz",GF_UNIT_FREQUENCY,1e3},{"mhz",GF_UNIT_FREQUENCY,1e6},{"ghz",GF_UNIT_FREQUENCY,1e9},
 {"m/s",GF_UNIT_SPEED,1},{"km/h",GF_UNIT_SPEED,1.0/3.6},{"mph",GF_UNIT_SPEED,.44704}
};
static size_t whitespace_at(const char *s,size_t n,size_t i) {
    unsigned char c=(unsigned char)s[i];
    if (c==' ' || c=='\t' || c=='\n' || c=='\r' || c=='\v' || c=='\f') return 1;
    if (n-i>=2 && c==0xc2 && (unsigned char)s[i+1]==0xa0) return 2;
    if (n-i>=3 && c==0xe2 && (unsigned char)s[i+1]==0x80 && (unsigned char)s[i+2]==0xaf) return 3;
    return 0;
}
static void trim(const char *s,size_t *start,size_t *end) {
    size_t i=*start,last;
    while (i<*end) { size_t n=whitespace_at(s,*end,i); if (!n) break; i+=n; }
    *start=i; last=i;
    while (i<*end) { size_t n=whitespace_at(s,*end,i); if (n) i+=n; else { ++i; last=i; } }
    *end=last;
}
static int equal(const char *a,size_t na,const char *b,size_t nb) {
    size_t i; if (na!=nb) return 0;
    for (i=0;i<na;++i) {
        unsigned char x=(unsigned char)a[i],y=(unsigned char)b[i];
        if (x>='A' && x<='Z') x=(unsigned char)(x-'A'+'a');
        if (y>='A' && y<='Z') y=(unsigned char)(y-'A'+'a');
        if (x!=y) return 0;
    }
    return 1;
}
static int currency(const char *s,size_t n) {
    static const char *const names[]={"€","$","£","¥","₹","eur","usd","gbp","chf","jpy","cny","sek","nok","dkk","pln","us$"};
    size_t i; for (i=0;i<sizeof names/sizeof names[0];++i) if (equal(s,n,names[i],strlen(names[i]))) return 1;
    return 0;
}
static size_t minus_at(const char *s,size_t end,size_t p) {
    if (p<end && (s[p]=='-' || s[p]=='+')) return 1;
    if (end-p>=3 && (unsigned char)s[p]==0xe2 &&
        (((unsigned char)s[p+1]==0x88 && (unsigned char)s[p+2]==0x92) ||
         ((unsigned char)s[p+1]==0x80 && (unsigned char)s[p+2]==0x93))) return 3;
    return 0;
}
static int number_start(const char *s,size_t end,size_t p) {
    return (s[p]>='0' && s[p]<='9') || s[p]=='.' || s[p]==',' || s[p]=='(' || minus_at(s,end,p);
}
static gf_status parse_decimal(const char *s,size_t start,size_t end,char decimal,double *result) {
    size_t p=start,group=0,groups=0,sign_len; int negative=0,decimal_seen=0,frac_digits=0,integer_digits=0;
    double n=0,fraction=.1; char thousands=decimal=='.'?',':'.';
    trim(s,&p,&end);
    if (end>p+1 && s[p]=='(' && s[end-1]==')') { negative=1; ++p; --end; trim(s,&p,&end); }
    sign_len=minus_at(s,end,p);
    if (sign_len) { if (sign_len>1 || s[p]=='-') negative=!negative; p+=sign_len; trim(s,&p,&end); }
    while (p<end) {
        char c=s[p]; size_t sep;
        if (c>='0' && c<='9') {
            if (decimal_seen) { n+=(c-'0')*fraction; fraction*=.1; ++frac_digits; }
            else { n=n*10+(c-'0'); ++group; ++integer_digits; }
            if (!isfinite(n)) return GF_OVERFLOW;
            ++p; continue;
        }
        if (c==decimal && !decimal_seen) {
            if (groups && group!=3) return GF_INVALID_FORMAT;
            decimal_seen=1; ++p; continue;
        }
        sep=whitespace_at(s,end,p);
        if (!decimal_seen && (c==thousands || c=='\'' || sep)) {
            if (!group || (!groups && (group>3 || s[p-group]=='0')) || (groups && group!=3)) return GF_INVALID_FORMAT;
            ++groups; group=0; p+=sep?sep:1; continue;
        }
        return GF_INVALID_FORMAT;
    }
    if ((!integer_digits && !frac_digits) || (decimal_seen && !frac_digits) || (groups && !decimal_seen && group!=3)) return GF_INVALID_FORMAT;
    *result=negative?-n:n; return GF_OK;
}
typedef struct { size_t number_start, number_end, unit_start, unit_end; int outer_negative; } number_parts;
static gf_status split_number(const char *text,size_t length,number_parts *out) {
    size_t start=0,end=length,num_start,num_end,unit_start,unit_end; int outer=0;
    trim(text,&start,&end); if (start==end) return GF_INVALID_FORMAT;
    if (end>start+1 && text[start]=='(' && text[end-1]==')') { outer=1; ++start; --end; trim(text,&start,&end); }
    num_start=start; while (num_start<end && !number_start(text,end,num_start)) ++num_start;
    if (num_start==end) return GF_INVALID_FORMAT;
    num_end=end; while (num_end>num_start && !(text[num_end-1]>='0' && text[num_end-1]<='9') && text[num_end-1]!=')') --num_end;
    if (num_end==num_start) return GF_INVALID_FORMAT;
    unit_start=start; unit_end=num_start; trim(text,&unit_start,&unit_end);
    if (unit_start!=unit_end) {
        size_t tail_start=num_end,tail_end=end; trim(text,&tail_start,&tail_end);
        if (tail_start!=tail_end || !currency(text+unit_start,unit_end-unit_start)) return GF_INVALID_FORMAT;
    } else { unit_start=num_end; unit_end=end; trim(text,&unit_start,&unit_end); }
    out->number_start=num_start; out->number_end=num_end; out->unit_start=unit_start;
    out->unit_end=unit_end; out->outer_negative=outer; return GF_OK;
}
gf_status gf_parse_formatted_number(const char *text,size_t length,const gf_number_format *f,double *value) {
    number_parts p; size_t i; double factor=1,n; gf_status status;
    if (!text || !f || !value || (f->decimal!='.' && f->decimal!=',') ||
        f->family<GF_UNIT_NONE || f->family>GF_UNIT_SPEED || (!f->unit && f->unit_length)) return GF_INVALID_ARGUMENT;
    status=split_number(text,length,&p); if (status!=GF_OK) return status;
    if (f->family!=GF_UNIT_NONE) {
        int found=0;
        for (i=0;i<sizeof units/sizeof units[0];++i) if (units[i].family==f->family &&
            equal(text+p.unit_start,p.unit_end-p.unit_start,units[i].name,strlen(units[i].name))) { factor=units[i].factor; found=1; break; }
        if (!found) return GF_INVALID_FORMAT;
    } else if (p.unit_end!=p.unit_start && (!f->unit ||
               !equal(text+p.unit_start,p.unit_end-p.unit_start,f->unit,f->unit_length))) return GF_INVALID_FORMAT;
    status=parse_decimal(text,p.number_start,p.number_end,f->decimal,&n); if (status!=GF_OK) return status;
    n*=p.outer_negative?-factor:factor; if (!isfinite(n)) return GF_OVERFLOW;
    *value=n; return GF_OK;
}

static unsigned family_mask(const char *text,size_t len) {
    size_t i; unsigned mask=0;
    for (i=0;i<sizeof units/sizeof units[0];++i) if (equal(text,len,units[i].name,strlen(units[i].name)))
        mask|=1u<<(unsigned)units[i].family;
    return mask;
}
static int known_unit(const char *text,size_t len) {
    static const char *const other[]={"%","‰","m²","m2","km²","qm","m³","m3",
        "°","°c","°f","mah","hpa","bar","psi","pa","db","lux","ppm","pcs","stk","x"};
    size_t i;
    if (currency(text,len) || family_mask(text,len)) return 1;
    for (i=0;i<sizeof other/sizeof other[0];++i) if (equal(text,len,other[i],strlen(other[i]))) return 1;
    return 0;
}
gf_status gf_detect_number_format(const char *const *values,const size_t *lengths,size_t count,gf_number_format *out) {
    size_t i,first_len=0,nonempty=0; const char *first_unit=NULL; unsigned mask=(1u<<(GF_UNIT_SPEED+1))-2u;
    int missing_unit=0,mixed=0,fits_dot=1,fits_comma=1,large_plain=0; gf_number_format f;
    if (!values || !lengths || !count || !out) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        number_parts p; size_t start=0,end=lengths[i],len; gf_status status;
        if (!values[i]) return GF_INVALID_ARGUMENT;
        trim(values[i],&start,&end); if (start==end) continue;
        status=split_number(values[i],lengths[i],&p); if (status!=GF_OK) return status;
        len=p.unit_end-p.unit_start; ++nonempty;
        if (!len) { missing_unit=1; continue; }
        if (!known_unit(values[i]+p.unit_start,len)) return GF_INVALID_FORMAT;
        mask&=family_mask(values[i]+p.unit_start,len);
        if (!first_unit) { first_unit=values[i]+p.unit_start; first_len=len; }
        else if (!equal(first_unit,first_len,values[i]+p.unit_start,len)) mixed=1;
    }
    if (!nonempty) return GF_INVALID_FORMAT;
    f.decimal='.'; f.unit=first_unit; f.unit_length=first_len; f.family=GF_UNIT_NONE;
    if (mixed) {
        unsigned bit; if (missing_unit || !mask) return GF_INVALID_FORMAT;
        for (bit=1;bit<=(unsigned)GF_UNIT_SPEED;++bit) if (mask&(1u<<bit)) break;
        f.family=(gf_unit_family)bit; f.unit=NULL; f.unit_length=0;
    }
    for (i=0;i<count;++i) {
        number_parts p; size_t start=0,end=lengths[i],j; double x;
        trim(values[i],&start,&end); if (start==end) continue;
        f.decimal='.';
        if (gf_parse_formatted_number(values[i],lengths[i],&f,&x)!=GF_OK) fits_dot=0;
        else {
            int punct=0; gf_number_format plain; (void)split_number(values[i],lengths[i],&p);
            plain=f; plain.family=GF_UNIT_NONE; plain.unit=values[i]+p.unit_start; plain.unit_length=p.unit_end-p.unit_start; /* as written, before the unit counts */
            if (gf_parse_formatted_number(values[i],lengths[i],&plain,&x)!=GF_OK) x=0;
            for (j=p.number_start;j<p.number_end;++j) if (values[i][j]=='.' || values[i][j]==',') { punct=1; break; }
            if (!punct && fabs(x)>=1000) large_plain=1;
        }
        f.decimal=','; if (gf_parse_formatted_number(values[i],lengths[i],&f,&x)!=GF_OK) fits_comma=0;
    }
    if (!fits_dot && !fits_comma) return GF_INVALID_FORMAT;
    if (fits_dot && fits_comma)
        f.decimal=(large_plain || (first_unit && (equal(first_unit,first_len,"%",1) || equal(first_unit,first_len,"‰",3))))?',':'.';
    else f.decimal=fits_dot?'.':',';
    *out=f; return GF_OK;
}
