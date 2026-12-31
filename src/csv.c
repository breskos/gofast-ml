/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/csv.h"

gf_status gf_csv_next(const void *data, size_t size, size_t *position, char delimiter,
                      char *scratch, size_t capacity, gf_csv_field *fields,
                      size_t field_capacity, size_t *field_count) {
    const unsigned char *in=(const unsigned char *)data;
    size_t pos,out=0,count=0; int done=0;
    if (!data || !position || !scratch || !fields || !field_count ||
        !delimiter || delimiter=='"' || delimiter=='\r' || delimiter=='\n' || *position>size)
        return GF_INVALID_ARGUMENT;
    pos=*position;
    while (pos<size) {
        if (in[pos]=='\n') { ++pos; continue; }
        if (in[pos]=='\r' && pos+1<size && in[pos+1]=='\n') { pos+=2; continue; }
        break;
    }
    if (pos==size) { *position=pos; *field_count=0; return GF_END; }
    while (!done) {
        size_t start=out; int quoted=0,closed=0;
        if (count==field_capacity) return GF_BUFFER_TOO_SMALL;
        if (pos<size && in[pos]=='"') { quoted=1; ++pos; }
        while (pos<size) {
            unsigned char c=in[pos];
            if (quoted) {
                if (c=='"') {
                    ++pos;
                    if (pos<size && in[pos]=='"') { c='"'; ++pos; }
                    else { closed=1; break; }
                } else if (c=='\r' && pos+1<size && in[pos+1]=='\n') { c='\n'; pos+=2; }
                else ++pos;
            } else {
                if (c==(unsigned char)delimiter || c=='\n' || (c=='\r' && pos+1<size && in[pos+1]=='\n')) break;
                if (c=='"') return GF_INVALID_FORMAT;
                ++pos;
            }
            if (out==capacity) return GF_BUFFER_TOO_SMALL;
            scratch[out++]=(char)c;
        }
        if (quoted && !closed) return GF_INVALID_FORMAT;
        fields[count].offset=start; fields[count].length=out-start; ++count;
        if (pos==size) done=1;
        else if (in[pos]==(unsigned char)delimiter) ++pos;
        else if (in[pos]=='\n') { ++pos; done=1; }
        else if (in[pos]=='\r' && pos+1<size && in[pos+1]=='\n') { pos+=2; done=1; }
        else return GF_INVALID_FORMAT;
    }
    *position=pos; *field_count=count; return GF_OK;
}
