/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/datetime.h"
#include <math.h>
#include <string.h>

static int whitespace(char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f'; }
static int number(const char *s,size_t end,size_t *pos,size_t min,size_t max,int *out) {
    size_t start=*pos; int value=0;
    while (*pos<end && *pos-start<max && s[*pos]>='0' && s[*pos]<='9') value=value*10+s[(*pos)++]-'0';
    if (*pos-start<min) return 0;
    *out=value; return 1;
}
static int consume(const char *s,size_t end,size_t *pos,char ch) {
    if (*pos==end || s[*pos]!=ch) return 0;
    ++*pos; return 1;
}
/* English names, in full or with three letters, in any case. */
static size_t letters(const char *s,size_t end,size_t at) { size_t n=0; while (at+n<end && ((s[at+n]>='A' && s[at+n]<='Z') || (s[at+n]>='a' && s[at+n]<='z'))) ++n; return n; }
static int same_name(const char *s,size_t n,const char *name) {
    size_t i; if (n!=3 && n!=strlen(name)) return 0;
    for (i=0;i<n;++i) if ((s[i]|32)!=(name[i]|32)) return 0;
    return 1;
}
static int month_name(const char *s,size_t end,size_t *pos,int *month) {
    static const char *const names[]={"January","February","March","April","May","June","July","August","September","October","November","December"};
    size_t n=letters(s,end,*pos); int i;
    for (i=0;i<12;++i) if (same_name(s+*pos,n,names[i])) { *month=i+1; *pos+=n; return 1; }
    return 0;
}
static void weekday_name(const char *s,size_t end,size_t *pos) { /* optional, with comma and space */
    static const char *const names[]={"Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"};
    size_t n=letters(s,end,*pos),i;
    if (end-*pos>n+2 && s[*pos+n]==',' && s[*pos+n+1]==' ') for (i=0;i<7;++i) if (same_name(s+*pos,n,names[i])) { *pos+=n+2; return; }
}
static int64_t days_from_civil(int year,int month,int day) {
    int era,year_of_era,day_of_year,day_of_era;
    year-=month<=2; era=(year>=0?year:year-399)/400; year_of_era=year-era*400;
    day_of_year=(153*(month+(month>2?-3:9))+2)/5+day-1;
    day_of_era=year_of_era*365+year_of_era/4-year_of_era/100+day_of_year;
    return (int64_t)era*146097+day_of_era-719468;
}
static void civil_from_days(int64_t z,int *year,int *month,int *day) {
    int64_t era,doe,yoe,y,doy,mp;
    z+=719468; era=(z>=0?z:z-146096)/146097; doe=z-era*146097;
    yoe=(doe-doe/1460+doe/36524-doe/146096)/365; y=yoe+era*400;
    doy=doe-(365*yoe+yoe/4-yoe/100); mp=(5*doy+2)/153;
    *day=(int)(doy-(153*mp+2)/5+1); *month=(int)(mp+(mp<10?3:-9));
    *year=(int)(y+(*month<=2));
}
static gf_status parse_unix(const char *text,size_t start,size_t end,int millis,gf_datetime *out) {
    uint64_t whole=0; size_t p=start,decimal_digits=0; double fraction=0,scale=.1,seconds; int64_t secs,days,rem;
    gf_datetime v;
    if (p==end || text[p]<'0' || text[p]>'9') return GF_INVALID_FORMAT;
    while (p<end && text[p]>='0' && text[p]<='9') {
        unsigned digit=(unsigned)(text[p++]-'0');
        if (whole>(UINT64_MAX-digit)/10) return GF_OVERFLOW;
        whole=whole*10+digit;
    }
    if (p<end && text[p]=='.' && !millis) {
        ++p;
        while (p<end && text[p]>='0' && text[p]<='9') {
            fraction+=(text[p++]-'0')*scale; scale*=.1; ++decimal_digits;
        }
        if (!decimal_digits) return GF_INVALID_FORMAT;
    }
    if (p!=end) return GF_INVALID_FORMAT;
    if (millis) { seconds=(double)whole/1000; secs=(int64_t)(whole/1000); }
    else { seconds=(double)whole+fraction; if (whole>INT64_MAX) return GF_OVERFLOW; secs=(int64_t)whole; }
    if (!(seconds>=946684800 && seconds<4102444800.0)) return GF_INVALID_FORMAT;
    memset(&v,0,sizeof v); v.has_date=1; v.has_time=1; v.unix_seconds=seconds;
    days=secs/86400; rem=secs%86400; civil_from_days(days,&v.year,&v.month,&v.day);
    v.hour=(int)(rem/3600); v.minute=(int)((rem%3600)/60); v.second=(int)(rem%60);
    *out=v; return GF_OK;
}
gf_status gf_datetime_parse(const char *text,size_t length,gf_datetime_format format,gf_datetime *out) {
    gf_datetime v; size_t p=0,end=length; int first=0,second=0,year=0,sign=1,zh=0,zm=0; double fraction=0,scale=.1;
    static const int days[]={31,28,31,30,31,30,31,31,30,31,30,31};
    if (!text || !out || format<GF_DATE_YMD_DASH || format>GF_DATE_MDY_NAME) return GF_INVALID_ARGUMENT;
    while (p<end && whitespace(text[p])) ++p;
    while (end>p && whitespace(text[end-1])) --end;
    if (p==end) return GF_INVALID_FORMAT;
    if (format==GF_DATE_UNIX_SECONDS || format==GF_DATE_UNIX_MILLISECONDS)
        return parse_unix(text,p,end,format==GF_DATE_UNIX_MILLISECONDS,out);
    memset(&v,0,sizeof v);
    if (format!=GF_TIME_HMS) {
        char sep=(format==GF_DATE_YMD_DASH || format==GF_DATE_YM_DASH?'-':format==GF_DATE_DMY_DOT || format==GF_DATE_DMY_DOT_SHORT?'.':'/');
        int short_year=format>=GF_DATE_DMY_DOT_SHORT && format<=GF_DATE_MDY_SLASH_SHORT;
        if (format==GF_DATE_YMD_DASH || format==GF_DATE_YMD_SLASH || format==GF_DATE_YM_DASH) {
            if (!number(text,end,&p,4,4,&year) || !consume(text,end,&p,sep) || !number(text,end,&p,format==GF_DATE_YM_DASH?2:1,2,&first)) return GF_INVALID_FORMAT;
            if (format==GF_DATE_YM_DASH) { if (p!=end) return GF_INVALID_FORMAT; second=1; }
            else if (!consume(text,end,&p,sep) || !number(text,end,&p,1,2,&second)) return GF_INVALID_FORMAT;
            v.month=first; v.day=second;
        } else if (format==GF_DATE_DMY_NAME) {
            weekday_name(text,end,&p);
            if (!number(text,end,&p,1,2,&v.day) || p==end || ((sep=text[p])!=' ' && sep!='-')) return GF_INVALID_FORMAT;
            ++p; if (!month_name(text,end,&p,&v.month) || !consume(text,end,&p,sep) || !number(text,end,&p,4,4,&year)) return GF_INVALID_FORMAT;
        } else if (format==GF_DATE_MDY_NAME) {
            if (!month_name(text,end,&p,&v.month) || !consume(text,end,&p,' ') || !number(text,end,&p,1,2,&v.day) ||
                !consume(text,end,&p,',') || !consume(text,end,&p,' ') || !number(text,end,&p,4,4,&year)) return GF_INVALID_FORMAT;
        } else {
            size_t width=short_year?2:4;
            if (!number(text,end,&p,1,2,&first) || !consume(text,end,&p,sep) ||
                !number(text,end,&p,1,2,&second) || !consume(text,end,&p,sep) ||
                !number(text,end,&p,width,width,&year)) return GF_INVALID_FORMAT;
            if (short_year) { if (p!=end) return GF_INVALID_FORMAT; year+=year>=69?1900:2000; }
            if (format==GF_DATE_MDY_SLASH || format==GF_DATE_MDY_SLASH_SHORT) { v.month=first; v.day=second; }
            else { v.day=first; v.month=second; }
        }
        v.year=year; v.has_date=1;
        if (year<1 || year>9999 || v.month<1 || v.month>12 || v.day<1 ||
            v.day>days[v.month-1]+(v.month==2 && (year%4==0 && (year%100!=0 || year%400==0)))) return GF_INVALID_FORMAT;
        if (p<end) {
            if (text[p]!='T' && text[p]!=' ') return GF_INVALID_FORMAT;
            ++p; if (p==end) return GF_INVALID_FORMAT; v.has_time=1;
        }
    } else v.has_time=1;
    if (v.has_time) {
        if (!number(text,end,&p,1,2,&v.hour) || !consume(text,end,&p,':') ||
            !number(text,end,&p,2,2,&v.minute)) return GF_INVALID_FORMAT;
        if (p<end && text[p]==':') {
            ++p; if (!number(text,end,&p,2,2,&v.second)) return GF_INVALID_FORMAT;
            if (p<end && (text[p]=='.' || text[p]==',')) {
                size_t start; ++p; start=p;
                while (p<end && text[p]>='0' && text[p]<='9') { fraction+=(text[p++]-'0')*scale; scale*=.1; }
                if (start==p) return GF_INVALID_FORMAT;
            }
        }
        if (v.hour>23 || v.minute>59 || v.second>59) return GF_INVALID_FORMAT;
        if (p<end && text[p]==' ') ++p; /* before AM, PM or a zone */
        if (end-p==2 && (text[p]=='A' || text[p]=='P') && text[p+1]=='M') {
            if (v.hour>12) return GF_INVALID_FORMAT;
            v.hour=v.hour%12+(text[p]=='P'?12:0); p+=2;
        } else if (p<end && text[p]=='Z') ++p;
        else if (end-p==3 && (!memcmp(text+p,"GMT",3) || !memcmp(text+p,"UTC",3))) p+=3;
        else if (p<end && (text[p]=='+' || text[p]=='-')) {
            sign=text[p++]=='-'?-1:1;
            if (!number(text,end,&p,2,2,&zh)) return GF_INVALID_FORMAT;
            (void)consume(text,end,&p,':');
            if (!number(text,end,&p,2,2,&zm) || zh>23 || zm>59) return GF_INVALID_FORMAT;
            v.timezone_minutes=sign*(zh*60+zm);
        }
    }
    if (p!=end) return GF_INVALID_FORMAT;
    v.unix_seconds=(v.has_date?(double)days_from_civil(v.year,v.month,v.day)*86400:0)+
                   v.hour*3600+v.minute*60+v.second+fraction-v.timezone_minutes*60;
    *out=v; return GF_OK;
}
gf_status gf_datetime_from_seconds(double seconds,int date,int time,gf_datetime *out) {
    gf_datetime v; double whole; int64_t day,rem;
    if (!out || !isfinite(seconds) || (date!=0 && date!=1) || (time!=0 && time!=1) || (!date && !time))
        return GF_INVALID_ARGUMENT;
    if ((date && (seconds< -62135596800.0 || seconds>=253402300800.0)) ||
        (!date && (seconds<0 || seconds>=86400))) return GF_INVALID_FORMAT;
    memset(&v,0,sizeof v); v.has_date=date; v.has_time=time; v.unix_seconds=seconds;
    whole=floor(seconds); day=(int64_t)floor(whole/86400.0); rem=(int64_t)whole-day*86400;
    if (date) civil_from_days(day,&v.year,&v.month,&v.day);
    if (time) { v.hour=(int)(rem/3600); v.minute=(int)((rem%3600)/60); v.second=(int)(rem%60); }
    *out=v; return GF_OK;
}
gf_status gf_datetime_features(const gf_datetime *v,double origin,int date,int time,double *out,size_t count) {
    size_t p=0; double angle,hour; int64_t days,weekday;
    const double two_pi=6.28318530717958647693;
    if (!v || !out || !isfinite(origin) || (date!=0 && date!=1) || (time!=0 && time!=1) ||
        (!date && !time) || (date && !v->has_date) || (time && !v->has_time) || !isfinite(v->unix_seconds)) return GF_INVALID_ARGUMENT;
    if (count!=(size_t)(date*9+time*3)) return GF_DIMENSION_MISMATCH;
    if (date) {
        if (v->year<1 || v->year>9999 || v->month<1 || v->month>12 || v->day<1 || v->day>31) return GF_INVALID_ARGUMENT;
        days=days_from_civil(v->year,v->month,v->day); weekday=(days+3)%7; if (weekday<0) weekday+=7;
        out[p]=(v->unix_seconds-origin)/86400;
        if (!isfinite(out[p])) return GF_OVERFLOW;
        ++p; out[p++]=v->month; out[p++]=v->day;
        out[p++]=(double)weekday; out[p++]=weekday>=5?1:0;
        angle=two_pi*(v->month-1)/12; out[p++]=sin(angle); out[p++]=cos(angle);
        angle=two_pi*(double)weekday/7; out[p++]=sin(angle); out[p++]=cos(angle);
    }
    if (time) {
        if (v->hour<0 || v->hour>23 || v->minute<0 || v->minute>59 || v->second<0 || v->second>59) return GF_INVALID_ARGUMENT;
        hour=v->hour+v->minute/60.0+v->second/3600.0; angle=two_pi*hour/24;
        out[p++]=hour; out[p++]=sin(angle); out[p++]=cos(angle);
    }
    return GF_OK;
}

static gf_status duration_number(const char *s,size_t end,size_t *pos,int allow_sign,double *result) {
    size_t digits=0; double n=0,fraction=.1; int sign=1;
    if (allow_sign && *pos<end && (s[*pos]=='+' || s[*pos]=='-')) { if (s[(*pos)++]=='-') sign=-1; }
    while (*pos<end && s[*pos]>='0' && s[*pos]<='9') {
        n=n*10+(s[(*pos)++]-'0'); ++digits; if (!isfinite(n)) return GF_OVERFLOW;
    }
    if (*pos<end && (s[*pos]=='.' || s[*pos]==',')) {
        ++*pos;
        while (*pos<end && s[*pos]>='0' && s[*pos]<='9') {
            n+=(s[(*pos)++]-'0')*fraction; fraction*=.1; ++digits;
        }
    }
    if (!digits) return GF_INVALID_FORMAT;
    *result=sign*n; return GF_OK;
}
static int unit_equal(const char *s,size_t n,const char *unit) {
    size_t i,len=strlen(unit); if (n!=len) return 0;
    for (i=0;i<n;++i) {
        unsigned char c=(unsigned char)s[i]; if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
        if (c!=(unsigned char)unit[i]) return 0;
    }
    return 1;
}
static int duration_factor(const char *s,size_t n,double *factor) {
    static const struct { const char *name; double factor; } units[]={
        {"ns",1e-9},{"us",1e-6},{"\xc2\xb5s",1e-6},{"\xce\xbcs",1e-6},
        {"ms",.001},{"msec",.001},{"millisecond",.001},{"milliseconds",.001},
        {"s",1},{"sec",1},{"secs",1},{"second",1},{"seconds",1},{"sek",1},{"sekunde",1},{"sekunden",1},
        {"m",60},{"min",60},{"mins",60},{"minute",60},{"minutes",60},{"minuten",60},
        {"h",3600},{"hr",3600},{"hrs",3600},{"hour",3600},{"hours",3600},{"std",3600},{"stunde",3600},{"stunden",3600},
        {"d",86400},{"day",86400},{"days",86400},{"tag",86400},{"tage",86400},{"tagen",86400},
        {"w",604800},{"wk",604800},{"week",604800},{"weeks",604800},{"woche",604800},{"wochen",604800}
    };
    size_t i; if (n && s[n-1]=='.') --n;
    for (i=0;i<sizeof units/sizeof units[0];++i) if (unit_equal(s,n,units[i].name)) { *factor=units[i].factor; return 1; }
    return 0;
}
static int duration_space(const char *s,size_t end,size_t *pos) {
    int found=0;
    while (*pos<end) {
        if (whitespace(s[*pos])) { ++*pos; found=1; }
        else if (end-*pos>=2 && (unsigned char)s[*pos]==0xc2 && (unsigned char)s[*pos+1]==0xa0) { *pos+=2; found=1; }
        else break;
    }
    return found;
}
static gf_status duration_clock(const char *s,size_t start,size_t end,double *result) {
    size_t p=start,begin; double hours=0,seconds=0,scale=.1; int minute=0,sec=0;
    begin=p; while (p<end && s[p]>='0' && s[p]<='9') { hours=hours*10+(s[p++]-'0'); if (!isfinite(hours)) return GF_OVERFLOW; }
    if (p==begin || !consume(s,end,&p,':') || !number(s,end,&p,2,2,&minute) || minute>=60) return GF_INVALID_FORMAT;
    if (p<end && s[p]==':') {
        ++p; if (!number(s,end,&p,2,2,&sec) || sec>=60) return GF_INVALID_FORMAT;
        seconds=sec;
        if (p<end && s[p]=='.') {
            ++p; begin=p;
            while (p<end && s[p]>='0' && s[p]<='9') { seconds+=(s[p++]-'0')*scale; scale*=.1; }
            if (p==begin) return GF_INVALID_FORMAT;
        }
    }
    if (p!=end) return GF_INVALID_FORMAT;
    *result=hours*3600+minute*60+seconds; return isfinite(*result)?GF_OK:GF_OVERFLOW;
}
static gf_status duration_iso(const char *s,size_t start,size_t end,double *result) {
    size_t p=start+1,count=0; int time=0; double total=0;
    if (p==end) return GF_INVALID_FORMAT;
    while (p<end) {
        double v,factor; char unit; gf_status status;
        if ((s[p]=='T' || s[p]=='t') && !time) { time=1; ++p; continue; }
        status=duration_number(s,end,&p,0,&v); if (status!=GF_OK) return status;
        if (p==end) return GF_INVALID_FORMAT;
        unit=s[p++]; if (unit>='a' && unit<='z') unit=(char)(unit-'a'+'A');
        if (time) factor=unit=='H'?3600:unit=='M'?60:unit=='S'?1:0;
        else factor=unit=='Y'?365*86400.0:unit=='M'?30*86400.0:unit=='W'?604800:unit=='D'?86400:0;
        if (!factor) return GF_INVALID_FORMAT;
        total+=v*factor; if (!isfinite(total)) return GF_OVERFLOW; ++count;
    }
    if (!count) return GF_INVALID_FORMAT;
    *result=total; return GF_OK;
}
gf_status gf_duration_parse(const char *text,size_t length,double *seconds) {
    size_t p=0,end=length,i; double result=0; int any=0,global_sign=1,compact=1; gf_status status;
    if (!text || !seconds) return GF_INVALID_ARGUMENT;
    duration_space(text,end,&p);
    while (end>p && whitespace(text[end-1])) --end;
    while (end>=p+2 && (unsigned char)text[end-2]==0xc2 && (unsigned char)text[end-1]==0xa0) end-=2;
    if (p==end) return GF_INVALID_FORMAT;
    for (i=p;i<end;++i) if (text[i]==':') { status=duration_clock(text,p,end,&result); if (status==GF_OK) *seconds=result; return status; }
    if (text[p]=='P' || text[p]=='p') { status=duration_iso(text,p,end,&result); if (status==GF_OK) *seconds=result; return status; }
    for (i=p;i<end;++i) if (whitespace(text[i]) || (unsigned char)text[i]==0xc2) { compact=0; break; }
    if (compact && (text[p]=='-' || text[p]=='+')) { if (text[p]=='-') global_sign=-1; ++p; }
    while (p<end) {
        size_t begin; double value,factor;
        duration_space(text,end,&p); if (p==end) break;
        status=duration_number(text,end,&p,!compact,&value); if (status!=GF_OK) return status;
        duration_space(text,end,&p);
        if (p==end && !any && value==0) { result=0; any=1; break; }
        begin=p;
        while (p<end && ((text[p]>='A' && text[p]<='Z') || (text[p]>='a' && text[p]<='z') ||
               (unsigned char)text[p]>=0x80)) {
            if (end-p>=2 && (unsigned char)text[p]==0xc2 && (unsigned char)text[p+1]==0xa0) break;
            ++p;
        }
        if (p<end && text[p]=='.' && (p+1==end || whitespace(text[p+1]))) ++p;
        if (!duration_factor(text+begin,p-begin,&factor)) return GF_INVALID_FORMAT;
        result+=value*factor; if (!isfinite(result)) return GF_OVERFLOW; ++any;
    }
    if (!any) return GF_INVALID_FORMAT;
    result*=global_sign; if (!isfinite(result)) return GF_OVERFLOW;
    *seconds=result; return GF_OK;
}

gf_status gf_datetime_detect(const char *const *values,const size_t *lengths,size_t count,
                              gf_datetime_format *format,int *has_date,int *has_time,double *origin) {
    static const gf_datetime_format order[]={GF_DATE_YMD_DASH,GF_DATE_YMD_SLASH,GF_DATE_YM_DASH,GF_DATE_DMY_DOT,GF_DATE_DMY_DOT_SHORT,
        GF_DATE_DMY_SLASH,GF_DATE_MDY_SLASH,GF_DATE_DMY_SLASH_SHORT,GF_DATE_MDY_SLASH_SHORT,GF_DATE_DMY_NAME,GF_DATE_MDY_NAME,GF_TIME_HMS,GF_DATE_UNIX_SECONDS,GF_DATE_UNIX_MILLISECONDS};
    size_t i,k; int valid_value=0;
    if (!values || !lengths || !count || !format || !has_date || !has_time || !origin) return GF_INVALID_ARGUMENT;
    for (i=0;i<count;++i) {
        size_t j=0;
        if (!values[i]) return GF_INVALID_ARGUMENT;
        while (j<lengths[i] && whitespace(values[i][j])) ++j;
        if (j<lengths[i]) valid_value=1;
    }
    if (!valid_value) return GF_INVALID_FORMAT;
    for (k=0;k<sizeof order/sizeof order[0];++k) {
        int found=0,date=0,time=0,ok=1; double earliest=0;
        for (i=0;i<count;++i) {
            size_t j=0; gf_datetime value; gf_status status;
            while (j<lengths[i] && whitespace(values[i][j])) ++j;
            if (j==lengths[i]) continue;
            status=gf_datetime_parse(values[i],lengths[i],order[k],&value);
            if (status!=GF_OK) { ok=0; break; }
            if (!found) { date=value.has_date; time=value.has_time; earliest=value.unix_seconds; found=1; }
            else {
                if (date!=value.has_date || time!=value.has_time) { ok=0; break; }
                if (value.unix_seconds<earliest) earliest=value.unix_seconds;
            }
        }
        if (ok && found) {
            *format=order[k]; *has_date=date; *has_time=time; *origin=date?earliest:0; return GF_OK;
        }
    }
    return GF_INVALID_FORMAT;
}
