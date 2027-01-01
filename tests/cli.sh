#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the gofast command end to end: sh tests/cli.sh build/gofast
set -eu
gofast=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(mktemp -d); server=
trap 'if [ -n "$server" ]; then kill "$server" 2>/dev/null || true; fi; rm -rf "$dir"' EXIT
cd "$dir"
fail() { echo "cli: $*" >&2; exit 1; }
has() { grep -qF -- "$2" "$1" || { cat "$1" >&2; fail "missing in $1: $2"; }; }
refuses() { want=$1; shift; if "$gofast" "$@" >out 2>&1; then fail "accepted: $*"; fi; has out "$want"; }

"$gofast" version >out; has out "gofast "
"$gofast" datasets >out; has out "smart-meter"
"$gofast" auto -h >out; has out "-target"

"$gofast" try orders -rows 700 -save orders.csv -out orders.gf -report orders.html -quick -trials 0 -learners linear,trees >out 2>&1
has out "left out: order (every value is different, like an ID)"; has out "time order by ordered"; has out "saved orders.gf"; has orders.html "</html>"; has orders.html "Candidates by accuracy"
"$gofast" evaluate orders.gf orders.csv -comma ';' -report eval.html >out; has out "accuracy"; has eval.html "Confusion matrix"
"$gofast" predict orders.gf orders.csv -comma ';' -keep=false >out; has out "prediction;p_late;p_on time"; [ "$(wc -l <out)" -eq 701 ] || fail "wrong number of predictions"
echo '[{"ordered": "14.03.2026 23:10", "packing": "35 min", "price": "\u20ac 12,50", "discount": "5 %", "express": "nein", "weight": "16,2 kg"}, {}]' >r.json
"$gofast" explain orders.gf r.json -top 2 >out; has out "contribution"; has out "all others"; "$gofast" explain orders.gf r.json -json -top 2 >out; has out '"contributions": [{"column": '
refuses "ONNX has no place for the column" export orders.gf

"$gofast" try spirals -rows 600 -save spirals.csv -out all.gf -learners linear -quick -trials 0 >out 2>&1
"$gofast" train spirals.csv -target arm -learner network -calibration none -out net.gf -report net.html >out 2>&1; has out "held out"; has net.html "Loss per epoch"; has net.html "layer  inputs"; has net.html "Findings"
"$gofast" evaluate net.gf spirals.csv -details >out; has out "summary for class a"; has out "ROC-AUC"
"$gofast" export net.gf >out; has out "classes: a, b"
"$gofast" import model.onnx -background spirals.csv -out back.gf >out; has out "network with 2 inputs"; has out "columns: x, y"; has out "target: arm"; has out "classes: a, b"
"$gofast" import model.onnx -names u,v -labels c,d -target side -out other.gf >out; has out "columns: u, v"; has out "target: side"; has out "classes: c, d"; refuses "-names has 1" import model.onnx -names u
"$gofast" predict net.gf spirals.csv -out a.csv; "$gofast" predict back.gf spirals.csv -out b.csv; cut -d, -f1-4 a.csv >a; cut -d, -f1-4 b.csv >b; cmp a b || fail "the model changed on its way through ONNX"
awk 'BEGIN { srand(3); print "color,size,price"; n = split("red green blue black white", c, " "); for (i = 0; i < 500; ++i) { k = int(rand()*n)+1; s = rand()*9; printf "%s,%.3f,%.3f\n", c[k], s, (k == 2 || k == 4 ? 20 : 5)+s+rand()/9 } }' >paint.csv
"$gofast" train paint.csv -target price -learner trees -out paint.gf >out 2>&1; has out "chose trees-native"; "$gofast" export paint.gf -out paint.onnx >out; has out "color, size"; has out "0 = "
"$gofast" import paint.onnx -background paint.csv -out paint2.gf >out; has out "target: price"; "$gofast" predict paint.gf paint.csv -keep=false >a; "$gofast" predict paint2.gf paint.csv -keep=false >b; cut -d, -f1 a | awk '{ printf "%.3f\n", $1 }' >a2; awk '{ printf "%.3f\n", $1 }' b >b2; cmp a2 b2 || fail "categories changed on their way through ONNX"
"$gofast" doctor net.gf spirals.csv >out; has out "parameters"

"$gofast" try smart-meter -rows 1000 -save meter.csv -out meter.gf -learners linear -quick -trials 0 >out 2>&1; has out "linear-lags"
"$gofast" predict meter.gf meter.csv -history meter.csv -keep=false >out; has out "prediction,low,high"
"$gofast" try drift -rows 3000 -save drift.csv -out drift.gf -learners linear -quick -trials 0 >out 2>&1
"$gofast" stream drift.csv -target label -warmup 500 -window 500 -retrain 500 -report stream.html >out; has out "the concept changes at row 1501"; has stream.html "<svg"; has out "forest: trees replaced at"
"$gofast" train drift.csv -target label -ignore concept -learner forest -out forest.gf >out 2>&1; has out "chose forest"; has out "held out"
"$gofast" evaluate forest.gf drift.csv >out; has out "accuracy"; "$gofast" predict forest.gf drift.csv >out; has out "prediction"
refuses "does not compete" auto drift.csv -target label -learners trees,forest
refuses "cannot be exported" export forest.gf

# settings of the caller
"$gofast" train paint.csv -target price -learner network -hidden 12x6 -epochs 30 -batch 16 -rate 0.02 -activation relu -layer-norm true -loss huber=1 -out own.gf >out 2>&1; has out "settings of the caller"; "$gofast" doctor own.gf paint.csv >out; has out "1      6       12"
"$gofast" train paint.csv -target price -learner trees -trees 40 -depth 3 -gaps trees -categories trees -monotone size=+1 -out own.gf >out 2>&1; has out "settings of the caller"; "$gofast" export own.gf >out; has out "categories are given as numbers"
"$gofast" auto paint.csv -target price -candidates "linear; trees depth=3 trees=100; network hidden=16" -ensemble voting -quick -trials 0 -out own.gf >out 2>&1; has out "trees depth=3 trees=100"; has out "chose voting"
"$gofast" auto spirals.csv -target arm -metric macro-auc -max-train 1m -class-weights a=2,b=1 -calibration platt -learners linear,trees -quick -trials 0 -out own.gf >out 2>&1; has out "macro AUC"; has out "calibration: log loss"
"$gofast" train meter.csv -target load -time timestamp -lags load=1,24 -diffs load=1 -windows load=max:24h,mean:6 -learner linear -out own.gf >out 2>&1; has out "chose"; echo '{"timestamp": 1770825600}' >one.json; "$gofast" explain own.gf one.json >out; has out "load lag 24"; has out "load max 1d"; has out "load change 1"
"$gofast" predict own.gf meter.csv -history meter.csv -keep=false >out; has out "prediction"
awk 'BEGIN { srand(5); print "a,b,y"; for (i = 0; i < 900; ++i) { a = rand(); b = rand(); printf "%.4f,%.4f,%.4f\n", a, b, 3*a+(b > 0.5 ? 2 : 0.4)*(rand()+rand()+rand()-1.5) } }' >noisy.csv # wide where b is large
for n in 1 3; do "$gofast" train noisy.csv -target y -learner trees -trees 60 -depth 3 -validation 0.25 -patience 5 -interval 0.8 -interval-from model -threads $n -report own.html -out own$n.gf >out 2>&1; has out "learned by the model"; done
cmp own1.gf own3.gf; "$gofast" predict own1.gf noisy.csv >out; has out "high"; "$gofast" export own1.gf >out; has out "onnx"
"$gofast" predict own1.gf noisy.csv -out own.csv; awk -F, 'NR > 1 { w = $(NF)-$(NF-1); if ($2 > 0.5) { wide += w; ++m } else { narrow += w; ++n } } END { exit !(wide/m > 1.8*narrow/n) }' own.csv
"$gofast" train paint.csv -target price -learner network -scale min-max -validation 0 -epochs 20 -interval-from model -threads 3 -out own.gf >out 2>&1; has out "chose network"; "$gofast" train paint.csv -target price -learner network -scale min-max -validation 0 -epochs 20 -interval-from model -threads 1 -out same.gf >out 2>&1; cmp own.gf same.gf
refuses "unknown scale" train paint.csv -target price -learner network -scale log
refuses "needs a share of the rows" train paint.csv -target price -learner network -validation 1
refuses "errors or model" train paint.csv -target price -interval-from data
refuses "needs sizes such as" train paint.csv -target price -learner network -hidden big
refuses "is a setting of train" auto paint.csv -target price -depth 3
refuses "unknown setting" auto paint.csv -target price -candidates "trees height=3"
refuses "needs at least two" auto paint.csv -target price -candidates "trees" -ensemble voting
refuses "column of the -time" train meter.csv -target load -lags load=1
refuses "unknown statistic" train meter.csv -target load -time timestamp -windows load=sum:3
refuses "-monotone needs" train paint.csv -target price -monotone size=up

# errors name their place and leave status 2
refuses "unknown command" fly
refuses "-target is required" auto orders.csv
refuses "has no column" auto spirals.csv -target nothing
refuses "unknown option" auto spirals.csv -target arm -fast
refuses "needs a number" auto spirals.csv -target arm -folds many
printf 'a,b\n1,2\n1\n' >bad.csv; refuses "line 3 has 1 fields" auto bad.csv -target b
printf 'a,b\n"1,2\n' >bad.csv; refuses "quote" auto bad.csv -target b
printf 'a,a\n1,2\n' >bad.csv; refuses "occurs twice" auto bad.csv -target a
: >bad.csv; refuses "empty" auto bad.csv -target a
refuses "not a model file" predict orders.csv orders.csv
refuses "no column" predict orders.gf spirals.csv
echo '{"weight": }' >bad.json; refuses "damaged JSON" explain orders.gf bad.json
echo '{"packing": "yesterday"}' >bad.json; refuses "does not fit" explain orders.gf bad.json
refuses "cannot be read" import orders.csv

command -v curl >/dev/null || { echo "command tests passed (server not tested: no curl)"; exit 0; }
start() { "$gofast" serve "$@" -addr 127.0.0.1:0 2>log & server=$!; i=0; while ! grep -q "serving .*http://.*:[0-9]" log; do i=$((i+1)); [ $i -lt 100 ] || { cat log >&2; fail "the server does not start"; }; sleep 0.1; done; url=$(sed -n 's/.*\(http:.*\)/\1/p' log); }
stop() { kill -TERM "$server"; wait "$server"; server=; has log "stopped"; }
start net.gf -learn -save live.gf -state state.bin -anomaly 0.05
curl -s "$url/health" >out; has out '"ok"'
curl -s "$url/model" >out; has out '"learner": "network"'
curl -s -d '{"x": 1.5, "y": "2"}' "$url/predict" >out; has out '"id": "1"'
curl -s -d '{"records": [{"x": 1, "y": 2}, {"x": "old"}]}' "$url/predict" >out; has out '"error"'
curl -s -d '{"x": 1.5, "y": 2}' "$url/explain" >out; has out '"contributions"'
curl -s -d '{"id": 1, "label": "a"}' "$url/feedback" >out; has out '"accepted": true'
curl -s -d '{"id": 77, "label": "a"}' "$url/feedback" >out; has out 'unknown or expired'
curl -s -o out -w '%{http_code}' -d '{"x": [' "$url/predict" >code; has code 400
curl -s -o out -w '%{http_code}' "$url/predict" >code; has code 405
curl -s -o out -w '%{http_code}' "$url/none" >code; has code 404
curl -s -o out -w '%{http_code}' -H 'Content-Length: 99999999999' -d 'x' "$url/predict" >code; has code 413
curl -s "$url/stats" >out; has out '"feedback": 1'
stop; [ -s state.bin ] || fail "no state was saved"
start net.gf -learn -state state.bin; has log "continued with the state"; stop
# many requests at once, next to a client that does not finish its own
start net.gf -threads 4
if command -v nc >/dev/null; then port=${url##*:}; { printf 'POST /predict HTTP/1.1\r\nContent-Length: 50\r\n\r\n{'; sleep 4; } | nc 127.0.0.1 "$port" >/dev/null 2>&1 & fi
i=0; while [ $i -lt 40 ]; do curl -s -m 3 -d '{"x": 1.5, "y": 2}' "$url/predict" >"many$i" & i=$((i+1)); [ $((i%10)) -ne 0 ] || sleep 0.1; done
i=0; while [ $i -lt 40 ]; do n=0; until [ -s "many$i" ]; do n=$((n+1)); [ $n -lt 40 ] || fail "request $i was not answered next to others"; sleep 0.1; done; cmp -s many0 "many$i" || fail "request $i got another answer"; i=$((i+1)); done
curl -s "$url/stats" >out; has out '"served": 40'; stop
mkdir versions; start forest.gf -learn -save grown.gf -state grown.bin -holdout 40 -snapshots versions
curl -s "$url/model" >out; has out '"learner": "forest"'
i=1; while [ $i -le 150 ]; do curl -s -d '{"a": 0.9, "b": 0.1, "c": 0.5}' "$url/predict" >out; has out "\"id\": \"$i\""; curl -s -d "{\"id\": $i, \"label\": \"up\"}" "$url/feedback" >out; has out '"accepted": true'; i=$((i+1)); done
curl -s "$url/stats" >out; has out '"trees_replaced"'; has out '"feedback": 150'; if grep -q '"published": 0' out; then fail "the forest published no version"; fi
stop; [ -s grown.gf ] || fail "the grown forest was not saved"; ls versions >out; has out "model-000002.gf"
"$gofast" evaluate grown.gf drift.csv >out; has out "accuracy"
start grown.gf -learn -state grown.bin; has log "continued with the state"; stop
"$gofast" train spirals.csv -target arm -learner linear -out fixed.gf >out 2>&1; refuses "needs a network or a forest" serve fixed.gf -learn
start meter.gf -history meter.csv
curl -s -d '{"records": [{"timestamp": 1770825600}, {"timestamp": 1770829200}]}' "$url/forecast" >out; has out '"predictions"'
curl -s -d '{"timestamp": 1770825600, "load": 5.5}' "$url/observe" >out; has out '"added": 1'
stop
echo "command tests passed"
