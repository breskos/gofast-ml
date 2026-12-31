/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/ordinal.h"
#include <string.h>
#define L(s) {s,sizeof(s)-1}
static const gf_text_span s0[]={L("very low"),L("low"),L("medium"),L("high"),L("very high")};
static const gf_text_span s1[]={L("very low"),L("low"),L("moderate"),L("high"),L("very high")};
static const gf_text_span s2[]={L("low"),L("mid"),L("high")};
static const gf_text_span s3[]={L("low"),L("medium"),L("high"),L("critical")};
static const gf_text_span s4[]={L("trivial"),L("minor"),L("major"),L("critical"),L("blocker")};
static const gf_text_span s5[]={L("xxs"),L("xs"),L("s"),L("m"),L("l"),L("xl"),L("xxl"),L("xxxl")};
static const gf_text_span s6[]={L("extra small"),L("small"),L("medium"),L("large"),L("extra large")};
static const gf_text_span s7[]={L("very poor"),L("poor"),L("fair"),L("good"),L("very good"),L("excellent")};
static const gf_text_span s8[]={L("very bad"),L("bad"),L("neutral"),L("good"),L("very good")};
static const gf_text_span s9[]={L("never"),L("rarely"),L("sometimes"),L("often"),L("always")};
static const gf_text_span s10[]={L("never"),L("seldom"),L("sometimes"),L("usually"),L("always")};
static const gf_text_span s11[]={L("strongly disagree"),L("disagree"),L("neutral"),L("agree"),L("strongly agree")};
static const gf_text_span s12[]={L("strongly disagree"),L("disagree"),L("neither agree nor disagree"),L("agree"),L("strongly agree")};
static const gf_text_span s13[]={L("very dissatisfied"),L("dissatisfied"),L("neutral"),L("satisfied"),L("very satisfied")};
static const gf_text_span s14[]={L("very unlikely"),L("unlikely"),L("neutral"),L("likely"),L("very likely")};
static const gf_text_span s15[]={L("beginner"),L("intermediate"),L("advanced"),L("expert")};
static const gf_text_span s16[]={L("first"),L("second"),L("third"),L("fourth"),L("fifth"),L("sixth"),L("seventh"),L("eighth"),L("ninth"),L("tenth")};
static const gf_text_span s17[]={L("sehr niedrig"),L("niedrig"),L("mittel"),L("hoch"),L("sehr hoch")};
static const gf_text_span s18[]={L("sehr gering"),L("gering"),L("mittel"),L("hoch"),L("sehr hoch")};
static const gf_text_span s19[]={L("klein"),L("mittel"),L("groß")};
static const gf_text_span s20[]={L("sehr schlecht"),L("schlecht"),L("mittel"),L("gut"),L("sehr gut")};
static const gf_text_span s21[]={L("ungenügend"),L("mangelhaft"),L("ausreichend"),L("befriedigend"),L("gut"),L("sehr gut")};
static const gf_text_span s22[]={L("nie"),L("selten"),L("manchmal"),L("oft"),L("immer")};
static const gf_text_span s23[]={L("trifft gar nicht zu"),L("trifft eher nicht zu"),L("teils teils"),L("trifft eher zu"),L("trifft voll zu")};
static const gf_text_span s24[]={L("anfänger"),L("fortgeschritten"),L("experte")};
#undef L
#define S(a) {a,sizeof(a)/sizeof((a)[0])}
static const gf_ordinal scales[]={S(s0),S(s1),S(s2),S(s3),S(s4),S(s5),S(s6),S(s7),S(s8),S(s9),S(s10),S(s11),S(s12),
 S(s13),S(s14),S(s15),S(s16),S(s17),S(s18),S(s19),S(s20),S(s21),S(s22),S(s23),S(s24)};
#undef S
gf_status gf_ordinal_encode(const gf_ordinal *o,const char *text,size_t length,char *scratch,size_t cap,size_t *index) {
    size_t i,n; gf_status status;
    if (!o || !o->levels || !o->count || !text || !scratch || !index) return GF_INVALID_ARGUMENT;
    status=gf_normalize_utf8(text,length,scratch,cap,&n); if (status!=GF_OK) return status;
    for (i=0;i<o->count;++i) {
        if (!o->levels[i].data && o->levels[i].length) return GF_INVALID_ARGUMENT;
        if (o->levels[i].length==n && (!n || !memcmp(o->levels[i].data,scratch,n))) { *index=i; return GF_OK; }
    }
    return GF_INVALID_FORMAT;
}
gf_status gf_ordinal_detect(const gf_text_span *values,size_t count,int skip_missing,char *scratch,size_t cap,gf_ordinal *out) {
    size_t i,k; gf_status status;
    if (!values || !count || !scratch || !out || (skip_missing!=0 && skip_missing!=1)) return GF_INVALID_ARGUMENT;
    for (k=0;k<sizeof scales/sizeof scales[0];++k) {
        size_t first=SIZE_MAX; int distinct=0,valid=1;
        for (i=0;i<count;++i) {
            size_t index; int missing=0;
            if (!values[i].data) return GF_INVALID_ARGUMENT;
            if (skip_missing) { status=gf_text_is_missing_utf8(values[i].data,values[i].length,&missing); if (status!=GF_OK) return status; }
            if (missing) continue;
            status=gf_ordinal_encode(scales+k,values[i].data,values[i].length,scratch,cap,&index);
            if (status==GF_BUFFER_TOO_SMALL) return status;
            if (status!=GF_OK) { valid=0; break; }
            if (first==SIZE_MAX) first=index; else if (index!=first) distinct=1;
        }
        if (valid && distinct) { *out=scales[k]; return GF_OK; }
    }
    return GF_INVALID_FORMAT;
}
