# Implementierungsstand gegenüber gopher-learn v0.21.1

**Referenz:** das annotierte Tag `v0.21.1` im benachbarten
`breskos/gopher-learn`, Commit `82bc5d6c23f6228476cad06c4cf6319c8af3fa96`.
Dieser Stand beschreibt den C-Quellcode in diesem PR. „Vorhanden“ bedeutet,
dass eine API und Implementierung existieren; es bedeutet weder vollständige
Go-Kompatibilität noch getestete Leistung auf Edge-Hardware. Kein historischer
Meilenstein der [Roadmap](../ROADMAP.md) ist abgeschlossen.

## Vorhandene Implementierung und verbleibende Lücken

| Bereich | Vorhanden im C-Port | Noch offen gegenüber v0.21.1 |
| --- | --- | --- |
| Netzwerke und Training | Float32-`GLN1`-Inferenz und Export, Float64-Dense-Netzwerke, Aktivierungen, Initialisierung, SGD/Momentum/Adam, Batch- und Layer-Normalisierung, Renormalisierung, Dropout, Clipping, gewichtetes Epochentraining und eigene Verlustgradienten. Siehe [`nn.h`](../include/gofast/nn.h), [`batch_network.h`](../include/gofast/batch_network.h), [`loss.h`](../include/gofast/loss.h). | Vollständige Trainingsengine- und Optimizer-State-Kompatibilität, numerische Referenztests für alle Operationen, deterministische Parallelität und Gerätevalidierung. |
| Daten, Schemas und Rohdatensätze | Speicherbasiertes CSV und LIBSVM, Splits und Folds, Skalierung, begrenzte automatische Schemaerkennung, Imputation, strukturierte Formate, Unicode-Textencoder und eine Pipeline für Positions- und Namensfelder. Lineare, logistische, Dense- und GBDT-Modelle können über ausgewählte Rohdatensätze trainiert werden. Siehe [`csv.h`](../include/gofast/csv.h), [`schema.h`](../include/gofast/schema.h), [`pipeline.h`](../include/gofast/pipeline.h), [`encoder.h`](../include/gofast/encoder.h). | Vollständige Go-Heuristiken für Schema, Datums-/Einheiten-/Textformate und sämtliche Encoder-Kombinationen; End-to-End-Referenzfixtures über alle Feldtypen. |
| Klassische Modelle und Bäume | Gewichtete lineare und logistische Regression, k-Means, PCA, Histogramm-GBDT mit numerischen/kategorialen Splits, Hoeffding-Bäume und Online-Bagging-Forest, Half-Space Trees. Siehe [`linear.h`](../include/gofast/linear.h), [`cluster.h`](../include/gofast/cluster.h), [`pca.h`](../include/gofast/pca.h), [`gbdt.h`](../include/gofast/gbdt.h), [`hoeffding.h`](../include/gofast/hoeffding.h), [`anomaly.h`](../include/gofast/anomaly.h). | Training und Optionen aller Go-Modelle vollständig nachbilden, Forest-Persistenz, Regression-Model-Leaves, detaillierte Go-Ausgabevergleiche. |
| Metriken und Modellauswahl | Konfusionsmatrix, Regressions-, Score- und Zuverlässigkeitsmetriken, Calibration/Threshold, Grid-/Random-Suche, lineare/logistische L2-Folds, Permutationswichtigkeit, Ensemble-Bausteine. Siehe [`evaluation.h`](../include/gofast/evaluation.h), [`calibration.h`](../include/gofast/calibration.h), [`tune.h`](../include/gofast/tune.h), [`auto.h`](../include/gofast/auto.h), [`ensemble.h`](../include/gofast/ensemble.h). | Vollständig integriertes Go-`auto`-Training mit Fold-lokalem Preprocessing, allen Metriken, Erklärungen und Persistenz. |
| Streams, Serie und Service | Page-Hinkley, begrenztes ADWIN, Prequential-Metriken, Window/Reservoir, Event-Replay, Feedback/Korrekturen, Guardrails, Shadow/History/Rollback, einfacher Dense-Service und Zeitreihenmerkmale. Siehe [`drift.h`](../include/gofast/drift.h), [`online.h`](../include/gofast/online.h), [`event.h`](../include/gofast/event.h), [`service.h`](../include/gofast/service.h), [`series.h`](../include/gofast/series.h). | Vollständiger Go-Onlinedienst mit Snapshots, Go-Service-State-JSON, Forest-Service, nebenläufiger Synchronisierung und kompletter Zeitreihenintegration. Das C-ADWIN hat eine feste Bucket-Grenze. |
| Erklärung, Intervalle und ONNX | Permutations- und TreeSHAP-Bausteine, einige Regressionsintervalle, ONNX-Export für Dense/Linear/Logistic und numerische GBDT. Siehe [`explain.h`](../include/gofast/explain.h), [`interval.h`](../include/gofast/interval.h), [`onnx.h`](../include/gofast/onnx.h). | ONNX-Import, kategoriale Tree-Exporte, Runtime-Interoperabilität, vollständige Intervall- und Erklärungsintegration. |
| Persistenz und Rohmodell | JSON für Scaler, Netzwerk, Batch-Netzwerk, lineare/logistische Modelle, k-Means, PCA, GBDT und bestimmte Optimizer; native Checkpoints für Events sowie numerische Raw-Linear/Logistic-Modelle. Ein gemeinsamer Raw-Model-Deskriptor kann mehrere Predictor-Typen ausführen und Rohdaten direkt auswerten. Siehe [`persist.h`](../include/gofast/persist.h), [`model.h`](../include/gofast/model.h). | Vollständige Go-`model`-JSON- und Trainingszustands-Kompatibilität; weitere native Checkpoints und alle Dateiversionen mit Referenzfixtures. |
| Go-`model`-JSON-Teilmenge | Version 2 schreiben; Version 2/3 lesen. Linear/Logistic mit Zahl, formatierten Zahlen, Boolean, Duration, Vektor (mindestens zwei Werte), Koordinaten, fehlenden Werten/Indikator und Eingabeskalierung. [Formatgrenzen](raw-go-model-json.md). | Dense/Batch-Network, GBDT, Forest, Ensemble, Encoder, Date/Ordinal und andere strukturierte Spalten, Calibration, Threshold, Target-Scaler, Intervalle, Series und Means im vollständigen Modellformat. |

## Build-Profile und Eigentum

- **Hosted (`make`)** enthält Rohdatenparser, Schema, JSON und Raw-Modelle.
  Es nutzt ISO C99, die C-Standardbibliothek und `libm`; keine externe
  Laufzeitbibliothek ist eingebunden. Modell-, Ausgabe- und Arbeitsbuffer sind
  überwiegend vom Aufrufer bereitzustellen. Details und Lebensdauern stehen
  in den öffentlichen Headern.
- **Embedded (`make HOSTED=0`)** lässt Parser, JSON und Rohdatenpipeline weg.
  Im Quellcode gibt es keine Aufrufe von `malloc`, `calloc`, `realloc`, `free`
  oder Thread-APIs. Die Eignung für konkrete MCUs, verfügbare Math-Routinen,
  RAM-Budget und Echtzeitverhalten sind nicht geprüft.
- [Makefile](../Makefile), [CMake](../CMakeLists.txt),
  [CI](../.github/workflows/ci.yml), [Beispiele](../examples) und die
  dokumentierten [Binärformate](raw-linear-state.md) sind Teil des PR.

## Nachgewiesene Qualität und offene Gates

- Lokal: `make test` und `make sanitize` — alle 13 vorhandenen Testprogramme
  bestanden; `make HOSTED=0` — erfolgreich. Diese Tests erfassen überwiegend ältere
  Module. Neue Rohmodell-, JSON-, Baum- und Servicepfade haben noch keine
  angemessenen dauerhaften Tests.
- In einem lokalen Linux-Alpine/GCC-Container: `make test` sowie Hosted- und
  Embedded-CMake-Build einschließlich `ctest` erfolgreich. Die GitHub-CI
  muss die Änderungen dieses PR zusätzlich bestätigen.
- Lokal: `make coverage` mit Xcode-`llvm-cov`/`llvm-profdata` — **17,56 %
  Zeilenabdeckung**, Gate 99 % **nicht erreicht**. Der PR darf nicht als
  vollständig oder releasefähig betrachtet werden. Das normale `make
  coverage` benötigt diese beiden LLVM-Tools im `PATH` oder als Make-Variablen.
- Einzelne C↔Go-Smoke-Checks für Raw-Model-JSON (Linear, Logistic,
  Imputation/Indikator, formatierte Zahlen, Vektor, Koordinaten) wurden lokal
  mit `persist.ReadModel`/`WriteModel` der Referenz durchgeführt. Diese
  temporären Checks sind noch keine eingecheckten Regressionstests.
- Fuzzing, CI auf den Zielplattformen, vollständige
  Referenzvergleiche und Leistungs-/RAM-/Binary-Size-Messungen auf MCU,
  Raspberry Pi und weiteren Edge-Geräten stehen noch aus. Es gibt keinen
  belegten Geschwindigkeitsvorteil gegenüber Go.

## Nächste Schritte bis zu einem Release

1. Referenzfixtures für jede vorhandene API-Familie und ihre Fehlerfälle
   einchecken; dauerhafte Tests und Sanitizer/Fuzzing ergänzen, dann 99 %
   gemessene Zeilenabdeckung mit sinnvollen Assertions erreichen.
2. Raw-Model-JSON für alle Go-Predictor- und Feldtypen sowie Calibration,
   Threshold, Intervall, Series und Ensemble vervollständigen; Roundtrips
   und fehlerhafte Dokumente gegen v0.21.1 prüfen.
3. Trainings-, Baum-, Auto- und Online-Service-Verhalten systematisch mit
   Go-Fixtures vergleichen und die oben genannten fehlenden Optionen
   implementieren. Die [Roadmap](../ROADMAP.md) führt die historische
   Zuordnung zu den Versionen 0.4 bis 0.21.1.
4. Hosted- und Embedded-Profile in CI auf realen Toolchains und Geräten
   bauen; anschließend Zeit, Speicher und Binärgröße auf repräsentativen
   Edge-Workloads gegen den gepinnten Go-Stand messen.
