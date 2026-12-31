// Copyright 2026 gofast-ml contributors.
// SPDX-License-Identifier: Apache-2.0
// Generate Unicode property tables from Go's standard unicode package.
// Run with: go run tools/generate_unicode.go > src/unicode_tables.h
package main

import (
    "fmt"
    "unicode"
)

func main() {
    fmt.Println("/* Generated from Go's unicode package. Unicode", unicode.Version, "; see licenses/go-unicode.txt. */")
    fmt.Println("static const struct unicode_range unicode_alnum[] = {")
    open := false
    var first, prev rune
    for r := rune(0); r <= unicode.MaxRune+1; r++ {
        yes := r <= unicode.MaxRune && (unicode.IsLetter(r) || unicode.IsDigit(r))
        if yes && !open { first, prev, open = r, r, true } else if yes { prev = r } else if open {
            fmt.Printf("{0x%x,0x%x},\n", first, prev)
            open = false
        }
    }
    fmt.Println("};")
    fmt.Println("static const struct unicode_case unicode_lower[] = {")
    open = false
    var delta rune
    for r := rune(0); r <= unicode.MaxRune+1; r++ {
        var diff rune
        if r <= unicode.MaxRune { diff = unicode.ToLower(r)-r }
        if diff != 0 {
            if open && r == prev+1 && diff == delta { prev = r } else {
                if open { fmt.Printf("{0x%x,0x%x,%d},\n", first, prev, delta) }
                first, prev, delta, open = r, r, diff, true
            }
        } else if open {
            fmt.Printf("{0x%x,0x%x,%d},\n", first, prev, delta)
            open = false
        }
    }
    fmt.Println("};")
}
