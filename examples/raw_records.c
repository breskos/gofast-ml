/* SPDX-License-Identifier: Apache-2.0 */
/* Hosted profile: cc -std=c99 -Iinclude examples/raw_records.c build/libgofast.a -lm -o raw_records */
#include "gofast/schema.h"
#include "gofast/model.h"
#include <stdio.h>
#include <string.h>

#define SPAN(s) {s, sizeof(s)-1}
int main(void) {
    const gf_text_span records[8]={SPAN("1"),SPAN("rot"),SPAN("2"),SPAN("blau"),
                                   SPAN("3"),SPAN("rot"),SPAN("4"),SPAN("blau")};
    const gf_text_span names[2]={SPAN("menge"),SPAN("farbe")};
    const double targets[4]={2,3,6,7};
    gf_schema_column schemas[2]; gf_pipeline_column columns[2]; gf_pipeline pipeline;
    gf_text_span column_values[4],documents[4],positional[2]; const char *pointers[4]; size_t lengths[4];
    gf_schema_text_config text_config; gf_schema_text_storage text_storage[2]; gf_text_encoder_type chosen[2];
    gf_dictionary_entry entries[8]; char dictionary_text[128],normalization[128],text_scratch[256];
    double scaler_matrix[12],offsets[3],factors[3],train_matrix[12],train_targets[4],fit_scratch[128];
    double coefficients[3],bias,features[3]; gf_raw_model model; gf_model_prediction prediction;
    const gf_named_field record[2]={{SPAN("farbe"),SPAN("rot")},{SPAN("menge"),SPAN("5")}};
    gf_status status;
#define CHECK(call) do { status=(call); if (status!=GF_OK) { \
    fprintf(stderr,"%s failed: %s\n",#call,gf_status_string(status)); return 1; } } while (0)
    CHECK(gf_schema_detect_table(records,4,2,names,NULL,NULL,4,0,schemas,2,column_values,pointers,lengths,4,NULL,0));
    CHECK(gf_schema_text_config_default(&text_config)); text_config.auto_select=0; text_config.type=GF_TEXT_DICTIONARY;
    memset(text_storage,0,sizeof text_storage);
    text_storage[1].entries=entries; text_storage[1].entry_capacity=8;
    text_storage[1].text=dictionary_text; text_storage[1].text_capacity=sizeof dictionary_text;
    text_storage[1].scratch=normalization; text_storage[1].scratch_capacity=sizeof normalization;
    CHECK(gf_schema_fit_text_table(schemas,2,records,4,NULL,NULL,4,&text_config,text_storage,2,documents,4,chosen,2));
    CHECK(gf_schema_build_pipeline(schemas,2,NULL,0,NULL,NULL,columns,2,&pipeline));
    CHECK(gf_pipeline_fit_numeric_scaler(&pipeline,records,4,2,NULL,4,GF_STANDARDIZE,scaler_matrix,12,
                                          offsets,factors,3,text_scratch,sizeof text_scratch));
    pipeline.offsets=offsets; pipeline.factors=factors;
    CHECK(gf_pipeline_linear_fit(&pipeline,records,4,2,NULL,4,targets,4,NULL,0,.01,train_matrix,12,
                                  train_targets,4,NULL,0,coefficients,&bias,fit_scratch,128,
                                  text_scratch,sizeof text_scratch));
    memset(&model,0,sizeof model); model.pipeline=&pipeline; model.task=GF_MODEL_REGRESSION; model.kind=GF_MODEL_LINEAR;
    model.predictor.linear.weights=coefficients; model.predictor.linear.features=3; model.predictor.linear.bias=bias;
    CHECK(gf_raw_model_predict_named(&model,names,2,record,2,positional,2,features,3,text_scratch,sizeof text_scratch,
                                      NULL,0,NULL,0,&prediction));
    printf("Vorhersage: %.3f\n",prediction.value);
#undef CHECK
    return 0;
}
