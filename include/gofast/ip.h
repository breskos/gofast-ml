/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GOFAST_IP_H
#define GOFAST_IP_H
#include "gofast/gofast.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { unsigned char bytes[16]; int ipv6, private_address; } gf_ip_address;
/* Parse IPv4 or IPv6 without operating-system or network dependencies.
 * IPv4-mapped IPv6 becomes IPv4. Zone identifiers and leading-zero IPv4
 * components are rejected. private_address includes private, loopback,
 * link-local-unicast and unspecified addresses, as in gopher-learn. */
gf_status gf_ip_parse(const char *text, size_t length, gf_ip_address *address);
/* Write the canonical /24 IPv4 or /48 IPv6 network as UTF-8 bytes without a
 * NUL terminator. Output and address must not overlap. */
gf_status gf_ip_network(const gf_ip_address *address, char *output, size_t capacity, size_t *written);
#ifdef __cplusplus
}
#endif
#endif
