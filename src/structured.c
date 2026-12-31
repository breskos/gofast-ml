/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/structured.h"
#include "gofast/ip.h"
#include <string.h>
static int space(unsigned char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f'; }
static int ascii_equal(const char *s,size_t n,const char *constant) {
    size_t i; if (strlen(constant)!=n) return 0;
    for (i=0;i<n;++i) {
        unsigned char c=(unsigned char)s[i]; if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
        if (c!=(unsigned char)constant[i]) return 0;
    }
    return 1;
}
static int domain_valid(const char *s,size_t len,size_t *tld_start) {
    size_t i,start=0,last=0,labels=0;
    if (!len) return 0;
    for (i=0;i<=len;++i) {
        if (i==len || s[i]=='.') {
            size_t j,n=i-start;
            if (!n || n>63 || s[start]=='-' || s[i-1]=='-') return 0;
            for (j=start;j<i;++j) {
                unsigned char c=(unsigned char)s[j];
                if (!((c>='A' && c<='Z') || (c>='a' && c<='z') || (c>='0' && c<='9') || c=='-')) return 0;
            }
            last=start; start=i+1; ++labels;
        }
    }
    if (labels<2 || len-last<2) return 0;
    for (i=last;i<len;++i) if (!((s[i]>='A' && s[i]<='Z') || (s[i]>='a' && s[i]<='z'))) return 0;
    *tld_start=last; return 1;
}
gf_status gf_email_parse(const char *text,size_t length,gf_email_parts *out) {
    static const char *const free_domains[]={"gmail.com","googlemail.com","yahoo.com","yahoo.de","yahoo.co.uk","yahoo.fr","ymail.com",
      "outlook.com","outlook.de","hotmail.com","hotmail.de","hotmail.co.uk","hotmail.fr","live.com","live.de","msn.com",
      "icloud.com","me.com","mac.com","aol.com","aol.de","mail.com","gmx.de","gmx.net","gmx.at","gmx.ch","gmx.com",
      "web.de","t-online.de","freenet.de","posteo.de","mailbox.org","proton.me","protonmail.com","tutanota.com",
      "zoho.com","yandex.com","yandex.ru","mail.ru","orange.fr","free.fr","libero.it","seznam.cz","wp.pl","o2.pl"};
    size_t start=0,end=length,at,tld,i; gf_email_parts result;
    if (!text || !out) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    at=start; while (at<end && text[at]!='@') {
        unsigned char c=(unsigned char)text[at];
        if (c==' ' || c=='\t' || c=='<' || c=='>' || c==',' || c==';' || c=='"') return GF_INVALID_FORMAT;
        ++at;
    }
    if (at==start || at==end || !domain_valid(text+at+1,end-at-1,&tld)) return GF_INVALID_FORMAT;
    result.domain.data=text+at+1; result.domain.length=end-at-1;
    result.tld.data=result.domain.data+tld; result.tld.length=result.domain.length-tld; result.freemail=0;
    for (i=0;i<sizeof free_domains/sizeof free_domains[0];++i)
        if (ascii_equal(result.domain.data,result.domain.length,free_domains[i])) { result.freemail=1; break; }
    *out=result; return GF_OK;
}

static int prefix(const char *s,size_t n,const char *prefix_text) {
    size_t i,m=strlen(prefix_text); if (n<m) return 0;
    for (i=0;i<m;++i) {
        unsigned char c=(unsigned char)s[i]; if (c>='A' && c<='Z') c=(unsigned char)(c-'A'+'a');
        if (c!=(unsigned char)prefix_text[i]) return 0;
    }
    return 1;
}
static int hex(unsigned char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return -1;
}
gf_status gf_url_parse(const char *text,size_t length,char *storage,size_t capacity,gf_url_parts *out) {
    size_t start=0,end=length,p,authority_end,host_start,host_end,i,tld=0,first_len=0,depth=0;
    int https=0,in_segment=0; gf_url_parts result; gf_ip_address address;
    if (!text || !out || (!storage && capacity)) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    if (prefix(text+start,end-start,"https://")) { p=start+8; https=1; }
    else if (prefix(text+start,end-start,"http://")) p=start+7;
    else if (prefix(text+start,end-start,"www.")) p=start;
    else return GF_INVALID_FORMAT;
    for (i=p;i<end;++i) if (text[i]==' ' || text[i]=='\t' || text[i]=='\r' || text[i]=='\n') return GF_INVALID_FORMAT;
    authority_end=p; while (authority_end<end && text[authority_end]!='/' && text[authority_end]!='?' && text[authority_end]!='#') ++authority_end;
    host_start=p; for (i=p;i<authority_end;++i) if (text[i]=='@') host_start=i+1;
    if (host_start==authority_end) return GF_INVALID_FORMAT;
    if (text[host_start]=='[') {
        host_end=host_start+1; while (host_end<authority_end && text[host_end]!=']') ++host_end;
        if (host_end==authority_end || gf_ip_parse(text+host_start+1,host_end-host_start-1,&address)!=GF_OK || !address.ipv6) return GF_INVALID_FORMAT;
        if (host_end+1<authority_end) {
            if (text[host_end+1]!=':') return GF_INVALID_FORMAT;
            for (i=host_end+2;i<authority_end;++i) if (text[i]<'0' || text[i]>'9') return GF_INVALID_FORMAT;
        }
        ++host_start;
    } else {
        host_end=host_start; while (host_end<authority_end && text[host_end]!=':') ++host_end;
        if (host_end<authority_end) for (i=host_end+1;i<authority_end;++i) if (text[i]<'0' || text[i]>'9') return GF_INVALID_FORMAT;
    }
    if (host_end==host_start) return GF_INVALID_FORMAT;
    if (prefix(text+host_start,host_end-host_start,"www.")) host_start+=4;
    result.host.data=text+host_start; result.host.length=host_end-host_start;
    result.tld.data=""; result.tld.length=0;
    if (gf_ip_parse(result.host.data,result.host.length,&address)!=GF_OK &&
        !ascii_equal(result.host.data,result.host.length,"localhost")) {
        if (!domain_valid(result.host.data,result.host.length,&tld)) return GF_INVALID_FORMAT;
        result.tld.data=result.host.data+tld; result.tld.length=result.host.length-tld;
    }
    p=authority_end; result.first_path.data=storage;
    while (p<end && text[p]!='?' && text[p]!='#') {
        unsigned char c=(unsigned char)text[p++];
        if (c=='%') {
            int a,b; if (end-p<2 || (a=hex((unsigned char)text[p]))<0 || (b=hex((unsigned char)text[p+1]))<0) return GF_INVALID_FORMAT;
            c=(unsigned char)(a*16+b); p+=2;
        }
        if (c=='/') { in_segment=0; continue; }
        if (!in_segment) { in_segment=1; ++depth; }
        if (depth==1) {
            if (storage) { if (first_len>=capacity) return GF_BUFFER_TOO_SMALL; storage[first_len]= (char)c; }
            if (first_len==SIZE_MAX) return GF_OVERFLOW;
            ++first_len;
        }
    }
    result.first_path.length=first_len; result.path_depth=depth; result.https=https; *out=result; return GF_OK;
}

gf_status gf_phone_parse(const char *text,size_t length,int plain,gf_phone_parts *out) {
    static const char *const codes[]={"20","27","30","31","32","33","34","36","39","40","41","43","44","45","46","47","48","49",
      "51","52","53","54","55","56","57","58","60","61","62","63","64","65","66","81","82","84","86","90","91","92","93","94","95","98"};
    size_t start=0,end=length,i,n=0,offset=0,country=0,prefix_len,j; int plus=0,skipped=0;
    char digits[32]; gf_phone_parts p;
    if (!text || !out || (plain!=0 && plain!=1)) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    for (i=start;i<end;++i) {
        unsigned char c=(unsigned char)text[i];
        if (!skipped && end-i>=3 && text[i]=='(' && text[i+1]=='0' && text[i+2]==')') { i+=2; skipped=1; continue; }
        if (c>='0' && c<='9') { if (n==sizeof digits) return GF_INVALID_FORMAT; digits[n++]=(char)c; }
        else if (c=='+' && i==start) plus=1;
        else if (c!=' ' && c!='-' && c!='/' && c!='.' && c!='(' && c!=')') return GF_INVALID_FORMAT;
    }
    memset(&p,0,sizeof p);
    if (!plus && n>=2 && digits[0]=='0' && digits[1]=='0') offset=2;
    else if (!plus) {
        if (!plain) return GF_INVALID_FORMAT;
        p.country[0]='0'; p.country_length=1;
        if (n && digits[0]=='0') offset=1;
    }
    if (!p.country_length) {
        size_t remaining=n-offset;
        if (!remaining) return GF_INVALID_FORMAT;
        country=(digits[offset]=='1' || digits[offset]=='7')?1:3;
        if (remaining>=2 && country!=1) for (j=0;j<sizeof codes/sizeof codes[0];++j)
            if (digits[offset]==codes[j][0] && digits[offset+1]==codes[j][1]) { country=2; break; }
        if (remaining<=country) return GF_INVALID_FORMAT;
        memcpy(p.country,digits+offset,country); p.country_length=country; offset+=country;
        if (offset<n && digits[offset]=='0') ++offset;
    }
    if (n-offset+p.country_length<6 || n-offset+p.country_length>16) return GF_INVALID_FORMAT;
    prefix_len=n-offset<3?n-offset:3; memcpy(p.prefix,digits+offset,prefix_len); p.prefix_length=prefix_len;
    *out=p; return GF_OK;
}
gf_status gf_postal_parse(const char *text,size_t length,int plain,gf_postal_parts *out) {
    static const char *const countries[]={"d","de","a","at","ch","f","fr","i","it","nl","b","be","l","lu","dk","s","se","n","no","fi","fin","pl","cz","sk","h","hu","e","es","p","pt","slo","hr","lt","lv","est","fl","li"};
    size_t start=0,end=length,dash=SIZE_MAX,i,j,code_start; int country=0,has_digit=0; gf_postal_parts p;
    if (!text || !out || (plain!=0 && plain!=1)) return GF_INVALID_ARGUMENT;
    while (start<end && space((unsigned char)text[start])) ++start;
    while (end>start && space((unsigned char)text[end-1])) --end;
    for (i=start;i<end;++i) if (text[i]=='-') { dash=i; break; }
    if (dash!=SIZE_MAX) for (j=0;j<sizeof countries/sizeof countries[0];++j)
        if (ascii_equal(text+start,dash-start,countries[j])) { country=1; break; }
    if (country) {
        code_start=dash+1;
        if (end-code_start<4 || end-code_start>5) return GF_INVALID_FORMAT;
        for (i=code_start;i<end;++i) if (text[i]<'0' || text[i]>'9') return GF_INVALID_FORMAT;
    } else {
        if (!plain) return GF_INVALID_FORMAT;
        if (dash!=SIZE_MAX) {
            int prefix_digit=0;
            for (i=start;i<dash;++i) if (text[i]>='0' && text[i]<='9') prefix_digit=1;
            if (!prefix_digit) return GF_INVALID_FORMAT;
        }
        code_start=start;
    }
    if (end-code_start<3 || end-code_start>10) return GF_INVALID_FORMAT;
    memset(&p,0,sizeof p); p.code_length=end-code_start;
    for (i=0;i<p.code_length;++i) {
        unsigned char c=(unsigned char)text[code_start+i];
        if (c>='a' && c<='z') c=(unsigned char)(c-'a'+'A');
        if (c>='0' && c<='9') has_digit=1;
        else if (!((c>='A' && c<='Z') || c==' ' || c=='-')) return GF_INVALID_FORMAT;
        p.code[i]=(char)c;
    }
    if (!has_digit) return GF_INVALID_FORMAT;
    *out=p; return GF_OK;
}

gf_status gf_structured_extract(gf_structured_part part,const char *text,size_t length,
                                 char *output,size_t capacity,size_t *written) {
    const char *data; size_t n=0; int missing; char buffer[64]; gf_status status;
    gf_email_parts email; gf_url_parts url; gf_phone_parts phone; gf_postal_parts postal; gf_ip_address ip;
    if (!text || !written || (!output && capacity) || part<GF_PART_IP_NETWORK || part>GF_PART_POSTAL_AREA) return GF_INVALID_ARGUMENT;
    status=gf_text_is_missing_utf8(text,length,&missing); if (status!=GF_OK) return status;
    if (missing) { *written=0; return GF_OK; }
    switch (part) {
    case GF_PART_IP_NETWORK:
        status=gf_ip_parse(text,length,&ip); if (status!=GF_OK) return status;
        status=gf_ip_network(&ip,buffer,sizeof buffer,&n); if (status!=GF_OK) return status; data=buffer; break;
    case GF_PART_EMAIL_DOMAIN:
    case GF_PART_EMAIL_TLD:
        status=gf_email_parse(text,length,&email); if (status!=GF_OK) return status;
        if (part==GF_PART_EMAIL_DOMAIN) { data=email.domain.data; n=email.domain.length; }
        else { data=email.tld.data; n=email.tld.length; }
        break;
    case GF_PART_URL_HOST:
    case GF_PART_URL_TLD:
    case GF_PART_URL_PATH:
        status=gf_url_parse(text,length,NULL,0,&url); if (status!=GF_OK) return status;
        if (part==GF_PART_URL_HOST) { data=url.host.data; n=url.host.length; }
        else if (part==GF_PART_URL_TLD) { data=url.tld.data; n=url.tld.length; }
        else {
            n=url.first_path.length;
            if (output && capacity<n) return GF_BUFFER_TOO_SMALL;
            if (output) {
                size_t i;
                status=gf_url_parse(text,length,output,capacity,&url); if (status!=GF_OK) return status;
                for (i=0;i<n;++i) if (output[i]>='A' && output[i]<='Z') output[i]=(char)(output[i]-'A'+'a');
            }
            *written=n; return GF_OK;
        }
        break;
    case GF_PART_PHONE_COUNTRY:
    case GF_PART_PHONE_PREFIX:
        status=gf_phone_parse(text,length,1,&phone); if (status!=GF_OK) return status;
        if (part==GF_PART_PHONE_COUNTRY) { data=phone.country; n=phone.country_length; }
        else { data=phone.prefix; n=phone.prefix_length; }
        break;
    case GF_PART_POSTAL_CODE:
    case GF_PART_POSTAL_REGION:
    case GF_PART_POSTAL_AREA:
        status=gf_postal_parse(text,length,1,&postal); if (status!=GF_OK) return status;
        data=postal.code; n=part==GF_PART_POSTAL_CODE?postal.code_length:part==GF_PART_POSTAL_REGION?1:2; break;
    default: return GF_INVALID_ARGUMENT;
    }
    if (output && capacity<n) return GF_BUFFER_TOO_SMALL;
    if (output && n) {
        size_t i; memcpy(output,data,n);
        if (part==GF_PART_EMAIL_DOMAIN || part==GF_PART_EMAIL_TLD || part==GF_PART_URL_HOST || part==GF_PART_URL_TLD)
            for (i=0;i<n;++i) if (output[i]>='A' && output[i]<='Z') output[i]=(char)(output[i]-'A'+'a');
    }
    *written=n; return GF_OK;
}
gf_status gf_structured_documents(gf_structured_part part,const gf_text_span *values,size_t values_count,
                                   const size_t *indices,size_t selected,gf_text_span *documents,size_t document_capacity,
                                   char *arena,size_t arena_capacity,size_t *written) {
    size_t i,used=0; gf_status status;
    if (!values || !documents || !arena || !written || part<GF_PART_IP_NETWORK || part>GF_PART_POSTAL_AREA)
        return GF_INVALID_ARGUMENT;
    if (document_capacity<selected) return GF_BUFFER_TOO_SMALL;
    if (!indices && selected>values_count) return GF_DIMENSION_MISMATCH;
    for (i=0;i<selected;++i) {
        size_t row=indices?indices[i]:i,n=0;
        if (row>=values_count) return GF_DIMENSION_MISMATCH;
        if (!values[row].data) return GF_INVALID_ARGUMENT;
        status=gf_structured_extract(part,values[row].data,values[row].length,NULL,0,&n); if (status!=GF_OK) return status;
        if (used>arena_capacity || n>arena_capacity-used) return GF_BUFFER_TOO_SMALL;
        documents[i].data=arena+used; documents[i].length=n;
        status=gf_structured_extract(part,values[row].data,values[row].length,arena+used,arena_capacity-used,&n);
        if (status!=GF_OK) return status;
        used+=n;
    }
    *written=used; return GF_OK;
}

gf_status gf_structured_dictionary_fit(gf_dictionary *model,gf_structured_part part,const gf_text_span *values,
                                        size_t values_count,const size_t *indices,size_t selected,size_t max_entries,
                                        gf_structured_dictionary_storage *storage) {
    size_t bytes; gf_status status;
    if (!model || !values || !selected || !max_entries || !storage || !storage->documents || !storage->selected ||
        !storage->arena || !storage->frequencies || !storage->entries || !storage->dictionary_text || !storage->normalization)
        return GF_INVALID_ARGUMENT;
    if (storage->document_capacity<selected || storage->frequency_capacity<selected) return GF_BUFFER_TOO_SMALL;
    status=gf_structured_documents(part,values,values_count,indices,selected,storage->documents,
                                    storage->document_capacity,storage->arena,storage->arena_capacity,&bytes);
    if (status!=GF_OK) return status;
    status=gf_text_select_frequent(storage->documents,selected,max_entries,storage->selected,
                                    storage->document_capacity,storage->frequencies,storage->frequency_capacity);
    if (status!=GF_OK) return status;
    return gf_dictionary_fit_utf8(model,GF_DICTIONARY_WHOLE,storage->selected,selected,storage->entries,
                                   storage->entry_capacity,storage->dictionary_text,storage->dictionary_text_capacity,
                                   storage->normalization,storage->normalization_capacity);
}
