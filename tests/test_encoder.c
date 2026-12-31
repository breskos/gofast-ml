/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/encoder.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static void tfidf(void) {
    gf_text_span docs[]={{"the cat sat",11},{"the dog sat",11},{"the cat ran",11},{"the bird",8}};
    const char *names[]={"bird","cat","dog","ran","sat","the"};
    gf_tfidf_term terms[12]; char words[128]; gf_tfidf model; double out[12]; size_t i;
    double cat=log(5.0/3)+1,den=sqrt(cat*cat+1);
    CHECK(gf_tfidf_fit_ascii(&model,docs,4,12,terms,12,words,sizeof words)==GF_OK && model.count==6);
    for (i=0;i<6;++i) CHECK(terms[i].length==strlen(names[i]) && !memcmp(words+terms[i].offset,names[i],terms[i].length));
    CHECK(gf_tfidf_encode_ascii(&model,"The CAT",7,out,6)==GF_OK);
    CHECK(fabs(out[1]-cat/den)<1e-12 && fabs(out[5]-1/den)<1e-12);
    CHECK(gf_tfidf_encode_ascii(&model,"unknown",7,out,6)==GF_OK);
    for (i=0;i<6;++i) CHECK(out[i]==0);
    CHECK(gf_tfidf_fit_ascii(&model,docs,4,2,terms,12,words,sizeof words)==GF_OK && model.count==2);
    CHECK(terms[0].length==3 && !memcmp(words+terms[0].offset,"cat",3));
    CHECK(terms[1].length==3 && !memcmp(words+terms[1].offset,"the",3));
    CHECK(gf_tfidf_encode_ascii(&model,"cat cat the!",12,out,2)==GF_OK && out[0]>out[1]);
    CHECK(gf_tfidf_encode_ascii(&model,"x",1,out,1)==GF_DIMENSION_MISMATCH);
    CHECK(gf_tfidf_encode_ascii(&model,"\xc3\xa4",2,out,2)==GF_INVALID_ARGUMENT);
    CHECK(gf_tfidf_fit_ascii(&model,docs,4,2,terms,1,words,sizeof words)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_tfidf_fit_ascii(&model,docs,4,2,terms,12,words,1)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_tfidf_fit_ascii(&model,docs,4,0,terms,12,words,sizeof words)==GF_INVALID_ARGUMENT);
    {
        gf_text_span empty[]={{NULL,0},{"!?",2}};
        CHECK(gf_tfidf_fit_ascii(&model,empty,2,3,terms,12,words,sizeof words)==GF_OK && model.count==0);
        CHECK(gf_tfidf_encode_ascii(&model,NULL,0,NULL,0)==GF_OK);
        empty[0].data="\xc3\xa4"; empty[0].length=2;
        CHECK(gf_tfidf_fit_ascii(&model,empty,2,3,terms,12,words,sizeof words)==GF_INVALID_ARGUMENT);
    }
}
static void dictionary(void) {
    gf_text_span docs[]={{"Red, CAR",8},{"red car",7},{"Blue bike",9},{"!!!",3}};
    gf_dictionary_entry entries[8]; gf_dictionary model; char storage[128],scratch[64]; double out[8];
    CHECK(gf_dictionary_fit_ascii(&model,GF_DICTIONARY_WHOLE,docs,4,entries,8,storage,sizeof storage)==GF_OK && model.count==3);
    CHECK(gf_dictionary_encode_ascii(&model," RED---car ",11,out,3,scratch,sizeof scratch)==GF_OK && out[0]==1 && out[1]==0 && out[2]==0);
    CHECK(gf_dictionary_encode_ascii(&model,"!!!",3,out,3,scratch,sizeof scratch)==GF_OK && out[2]==1);
    CHECK(gf_dictionary_encode_ascii(&model,"unknown",7,out,3,scratch,sizeof scratch)==GF_OK && out[0]==0 && out[1]==0 && out[2]==0);
    CHECK(gf_dictionary_fit_ascii(&model,GF_DICTIONARY_TOKENS,docs,4,entries,8,storage,sizeof storage)==GF_OK && model.count==4);
    CHECK(gf_dictionary_encode_ascii(&model,"CAR, bike, car",14,out,4,scratch,sizeof scratch)==GF_OK);
    CHECK(out[0]==0 && out[1]==1 && out[2]==0 && out[3]==1);
    CHECK(gf_dictionary_encode_ascii(&model,"x",1,out,3,scratch,sizeof scratch)==GF_DIMENSION_MISMATCH);
    CHECK(gf_dictionary_encode_ascii(&model,"long",4,out,4,scratch,1)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dictionary_encode_ascii(&model,"\xc3\xa4",2,out,4,scratch,sizeof scratch)==GF_INVALID_ARGUMENT);
    CHECK(gf_dictionary_fit_ascii(&model,GF_DICTIONARY_TOKENS,docs,4,entries,1,storage,sizeof storage)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dictionary_fit_ascii(&model,GF_DICTIONARY_WHOLE,docs,4,entries,8,storage,1)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_dictionary_fit_ascii(&model,(gf_dictionary_mode)7,docs,4,entries,8,storage,sizeof storage)==GF_INVALID_ARGUMENT);
}
static void ngrams(void) {
    gf_text_span docs[]={{"ABaba",5},{"A B",3},{"aba",3}};
    gf_tfidf_term grams[16]; gf_ngrams model; char storage[128],scratch[64]; double out[16];
    CHECK(gf_ngrams_fit_ascii(&model,docs,3,2,3,.2,grams,16,storage,sizeof storage,scratch,sizeof scratch)==GF_OK);
    CHECK(model.count==3 && !memcmp(storage+grams[0].offset,"ab",2) && !memcmp(storage+grams[1].offset,"ba",2) && !memcmp(storage+grams[2].offset," b",2));
    CHECK(gf_ngrams_encode_ascii(&model,"AB ba",5,out,3,scratch,sizeof scratch)==GF_OK && out[0]==1 && out[1]==1 && out[2]==1);
    CHECK(gf_ngrams_encode_ascii(&model,"x",1,out,3,scratch,sizeof scratch)==GF_OK && out[0]==0 && out[1]==0 && out[2]==0);
    CHECK(gf_ngrams_encode_ascii(&model,"x",1,out,2,scratch,sizeof scratch)==GF_DIMENSION_MISMATCH);
    CHECK(gf_ngrams_encode_ascii(&model,"\xc3\xa4",2,out,3,scratch,sizeof scratch)==GF_INVALID_ARGUMENT);
    CHECK(gf_ngrams_fit_ascii(&model,docs,3,0,3,.2,grams,16,storage,sizeof storage,scratch,sizeof scratch)==GF_INVALID_ARGUMENT);
    CHECK(gf_ngrams_fit_ascii(&model,docs,3,2,3,.2,grams,1,storage,sizeof storage,scratch,sizeof scratch)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_ngrams_fit_ascii(&model,docs,3,2,3,.2,grams,16,storage,1,scratch,sizeof scratch)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_ngrams_fit_ascii(&model,docs,3,2,3,.2,grams,16,storage,sizeof storage,scratch,1)==GF_BUFFER_TOO_SMALL);
}
int main(void) {
    double data[]={3,1,2,1,3,4},values[6],output[4],input[]={3,4}; size_t offsets[3]; gf_float_categories m;
    CHECK(gf_float_categories_fit(&m,data,3,2,2,offsets,3,values,6)==GF_OK);
    CHECK(m.dimensions==2 && m.value_count==4 && offsets[0]==0 && offsets[1]==2 && offsets[2]==4);
    CHECK(values[0]==2 && values[1]==3 && values[2]==1 && values[3]==4);
    CHECK(gf_float_categories_encode(&m,input,2,output,4)==GF_OK);
    CHECK(output[0]==0 && output[1]==1 && output[2]==0 && output[3]==1);
    input[0]=100; input[1]=0; CHECK(gf_float_categories_encode(&m,input,2,output,4)==GF_OK);
    CHECK(output[0]==0 && output[1]==0 && output[2]==0 && output[3]==0);
    CHECK(gf_float_categories_encode(&m,input,1,output,4)==GF_DIMENSION_MISMATCH);
    input[0]=NAN; CHECK(gf_float_categories_encode(&m,input,2,output,4)==GF_INVALID_ARGUMENT);
    CHECK(gf_float_categories_fit(NULL,data,3,2,2,offsets,3,values,6)==GF_INVALID_ARGUMENT);
    CHECK(gf_float_categories_fit(&m,data,SIZE_MAX,2,2,offsets,3,values,6)==GF_OVERFLOW);
    CHECK(gf_float_categories_fit(&m,data,3,2,2,offsets,2,values,6)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_float_categories_fit(&m,data,3,2,2,offsets,3,values,2)==GF_BUFFER_TOO_SMALL);
    CHECK(gf_float_categories_fit(&m,data,3,2,1,offsets,3,values,6)==GF_OVERFLOW);
    data[2]=NAN; CHECK(gf_float_categories_fit(&m,data,3,2,2,offsets,3,values,6)==GF_INVALID_ARGUMENT);
    {
        double h[8]; size_t i; const char *text="Hello HELLO, 123 edge!";
        CHECK(gf_hashing_encode_ascii(text,22,h,8)==GF_OK);
        for (i=0;i<8;++i) CHECK(h[i]==(i==3 ? -1 : (i==4 ? 1 : 0)));
        CHECK(gf_hashing_encode_ascii("\xc3\xa4",2,h,8)==GF_INVALID_ARGUMENT);
        CHECK(gf_hashing_encode_ascii(NULL,0,h,8)==GF_INVALID_ARGUMENT);
        CHECK(gf_hashing_encode_ascii("x",1,h,SIZE_MAX)==GF_OVERFLOW);
        CHECK(gf_hashing_encode_ascii("!",1,h,8)==GF_OK && h[3]==0);
    }
    tfidf(); dictionary(); ngrams(); puts("encoder tests passed"); return 0;
}
