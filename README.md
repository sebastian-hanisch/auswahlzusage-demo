# Was wird eigentlich zugesagt? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-auswahlzusage-demo.streamlit.app/)**

Erste Demo der Reihe „Die beste Variante wählen erklärt“ (Teilgebiet der Simulationsoptimierung: Auswahl aus endlich vielen Varianten) für die Website
„Sebastian Hanisch – Operations Research und Machine Learning“. Eine Simulation liefert zu jeder Variante nur verrauschte Läufe. Die Frage der Reihe: **Welche Variante nimmt man,
und was ist die Zusage „das ist die beste“ wert?** Diese Demo nimmt **Rinotts zweistufiges Verfahren**, rechnet seine zwei Zusagen für normale Läufe exakt, prüft sie an einer
simulierten Lkw-Abfertigung, bei der die erwarteten Kosten jeder Variante exakt bekannt sind, und vergleicht mit Bechhofer (bekannte Streuung) und einem Verfahren ohne
Indifferenzzone. Die Verfahren sind bekannt (Ranking and Selection); eine Neuheit wird nicht behauptet.

## Warum dieses Problem

Wer unter mehreren Einstellungen eines Systems die beste sucht und sie nur simulieren kann, bekommt für jede nur Stichproben. Verfahren wie das von Rinott versprechen „mit 95 %“.
Die Frage ist, **worauf** sich diese 95 % beziehen: auf die Wahl der besten Variante oder auf die Wahl einer ausreichend guten, und unter welchen Voraussetzungen.

## Kernaussage

**Rinotts „95 %“ sind zwei Zusagen, beide für unabhängige, normale Läufe: Liegt die beste mindestens δ vorn, wählt das Verfahren mit mindestens 95 % die beste (PCS); in jeder Lage
wählt es mit mindestens 95 % eine, die weniger als δ hinter der besten liegt (PGS). „Mit 95 % ist das die beste“ folgt daraus nicht.**

Gilt nur mit:

* **Voraussetzungen beider Zusagen:** je Variante unabhängige, normale Läufe, Varianten voneinander unabhängig, ohne Aussieben (Eckman und Henderson, Winter Simulation Conference 2018, Abschnitt 3.2).
* **PCS außerhalb der Indifferenzzone:** Liegen andere knapp dahinter, kann sie weit unter 95 % liegen. Exakt, k = 10, δ = 0,5, n0 = 20, Mittel in Stufen von 0,1 (vier weitere Varianten weniger als δ zurück): PCS 63,1 % bei PGS 99,9 %.
* **Gegenlage:** Wo die Zusage greift oder die beste weit vorn liegt, kann die PCS deutlich über 95 % liegen. Exakt, n0 = 20, über k = 2, 3, 5, 10, 25 und δ = 0,25, 0,5, 1: Treppe mit Stufe δ (Zusage gilt) 95,1 bis 99,9 %;
  beste 3δ vorn über 99,99 %. Eine höhere Quote als die zugesagte ist kein Fehler des Verfahrens.
* **An der Lkw-Abfertigung sind die Läufe nicht normal** (die Schichtkosten sind rechtsschief). Dort folgt auch die PGS nicht aus dem Satz. Bei den **Kosten** der Anlage, so wie sie ist, lag die gute Wahl in keiner der
  18 gemessenen Einstellungen unter 99,9 % (eine einzige schlechte Wahl in 64 000 Auswahlen aus dem Vorrat); die PCS lag bei 42,8 bis 61,6 %, ihre Zusage greift in keiner dieser Einstellungen.
* **Für eine andere Kennzahl derselben Anlage und für eine konstruierte Lage gilt das nicht:** Bei der Kennzahl „abgewiesene Lkw“ mit δ = Abstand zur Zweitbesten lag Rinott mit n0 = 10 bei 92,5 % (PCS, zugleich PGS), mit n0 = 20 bei 97,0 %.
  In einer konstruierten ungünstigsten Lage bei den Kosten lag er mit n0 = 10 bei 89,7 % und mit n0 = 20 bei 92,6 % (dort ist die PGS gleich der PCS).

## Modell

* **Aufgabe:** k Varianten; jeder **Lauf** (Replikation) liefert einen verrauschten Wert; man wählt eine Variante. Alle Verfahrensmodule **maximieren** Erträge; bei Kosten ist der Ertrag minus die Kosten. Die Läufe, die die App zieht, werden an einer Stelle gedreht (`asz_vehikel.ertrag`); die Anzeige und der Erzeuger der vorgerechneten Tabellen (frisch simulierte Schichten, andere Kennzahl, konstruierte Lage) drehen das Vorzeichen selbst.
* **PCS** (probability of correct selection): Wahrscheinlichkeit, die beste zu wählen. **PGS(δ)** (probability of good selection): eine Variante **weniger als** δ hinter der besten zu wählen (genau δ dahinter zählt nicht).
  **Indifferenzzone:** Die PCS ist zugesagt, wenn die beste mindestens δ vorn liegt.
* **Zähleinheit:** Läufe über alle Varianten summiert, erste Stufe mitgezählt, sonst ausdrücklich „je Variante“. An der Lkw-Abfertigung ist ein Lauf eine Schicht.
* **Synthetische Lagen** (normale Läufe, Streuung 1): ungünstigste Lage (alle anderen genau δ hinter der besten), „viele knapp dahinter“ (Treppe mit Stufe δ/5), beste 3δ vorn, Treppe mit Stufe δ, zufällige Mittel aus N(0, 1);
  wahlweise streut die beste doppelt so stark. Experiment 1 benutzt: ungünstigste Lage, beste 2δ vorn, Treppe mit Stufe 2δ.
* **Lkw-Abfertigung:** drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8, 8; Ankünfte 18 Lkw je Stunde; je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde (exponentiell); eine Stufe beginnt nur, wenn dahinter ein freier, nicht vergebener
  Platz ist; an der vollen Einfahrt wird abgewiesen; 8-Stunden-Schicht ab leerem Gate. 10 Arbeitskräfte auf die Stufen verteilt: 36 Verteilungen, 15 mit mindestens zwei je Stufe. Kosten = Lkw-Stunden + 3 × abgewiesene Lkw.
  Die erwarteten Werte sind **exakt** (instationäre Markov-Kette, Uniformisierung): beste Verteilung (3,3,4) mit 80,488, dann (2,4,4) mit +0,111, (2,3,5) mit +3,231 und (3,4,3) mit +29,723.
* **Vorrat:** je Verteilung 20 000 unabhängig simulierte Schichten (`data/asz_vorrat.npz`, 2,5 MB). **Jede Spalte ist auf die exakte Wahrheit verschoben** (größte Verschiebung 0,86 bei (2,6,2)); Form und Streuung bleiben (Streuung
  bei den 15 Verteilungen 23,5 bis 56,7; Schiefe der Kosten bei (3,3,4) +1,5). Die Verfahren ziehen daraus **mit Zurücklegen** und unabhängig je Variante. Mit frisch simulierten, unverschobenen Schichten gegengeprüft ist Rinott nur für k = 15 mit δ = 5 und 2.
* **Zufall:** SplitMix64 (Vorlage aus dem Website-Repo) in `asz_rng.py`, dazu eine vektorisierte numpy-Fassung mit derselben Ganzzahlfolge. Beobachtung j der Variante i in Wiederholung m ist eine feste Funktion von
  (Zufalls-Seed, m, i, j). Abstimmen, Messen und frische Schichten haben getrennte Seeds (1001, 2002, 3003). Die Formeln stehen im Expander 📐 der App.

## Methodik

* **Rinott** (Hauptverfahren): n0 Läufe je Variante, Stichprobenvarianz S², N = max(n0, ⌈(h·S/δ)²⌉), gewöhnliches Gesamtmittel. h wird selbst integriert (u = ln y, 200 Knoten, ohne scipy). Rinott ist nicht Dudewicz–Dalal
  (k = 10, n0 = 10: h = 4,2895 gegen 4,0384; für k = 2 fallen beide zusammen).
* **Exakte Rechnung** für normale Läufe (Standardumformung): N hängt nur an S² (Chi-Quadrat), das Gesamtmittel ist bei gegebenem N normal. Daraus folgen die Wahlwahrscheinlichkeiten für jede Mittelwertlage per Quadratur (`asz_exakt.py`).
* **Bechhofer** (Experiment 4): gemeinsame bekannte Streuung, einstufig. **KN** (Kim und Nelson; nur Vergleich in Experiment 5): fortlaufendes Aussieben, mit δ. **Ohne Indifferenzzone** (Experiment 5): Procedure 2 von Fan und Hong, Abbruch nach 20 000 Läufen je Variante.
* **Abstimmen:** „abgestimmtes“ n0 an der Lkw-Abfertigung aus 10, 20, 40, …, 640, so gewählt, dass die mittlere Zahl der Schichten (aus der ersten Stufe gerechnet) am kleinsten ist, auf dem Abstimm-Seed: δ = 20, 10, 5, 2, 1 → n0 = 40, 80, 320, 640, 640 bei k = 15; 80, 160, 320, 640 bei k = 36 für δ = 20, 10, 5, 2. 640 ist der Rand des Rasters.
  In Experiment 5: KN n0 aus 10, 20, 40, 80 für die Lage „Abstand = δ“ → 20; für das Verfahren ohne δ ist auf demselben Raster (beim Abstand 0,5) ebenfalls n0 = 20 am sparsamsten. Die App zeigt zusätzlich n0 = 10. Für das auf δ = 1 eingestellte KN ist beim Abstand 1 auf demselben Raster n0 = 10 am sparsamsten; die App zeigt es beim Abstand 1 mit n0 = 10 und 20.

## Befunde (gemessen, keine Behauptungen)

„Exakt“ heißt Quadratur ohne Zufall; „gemessen“ nennt Wiederholungen der ganzen Auswahl. Gemessene Anteile haben einen Standardfehler (bei 4 000 Wiederholungen höchstens 0,8 Prozentpunkte).

| Frage | Befund | Art, Test |
|---|---|---|
| Ist die richtige Wahl teurer als der Wert? | Ungünstigste Lage mit Abstand δ = 0,25, Läufe je Variante für 95 % (richtige Wahl / Wert der gewählten auf ±δ / alle Werte): k = 2: 87 / 62 / 81; k = 10: 187 / 94 / 126; k = 50: 265 / 138 / 173. Die richtige Wahl kostet hier das 1,4- bis 2-Fache des Werts. | exakt, `test_ordnen_und_messen` |
| Gilt das allgemein? | Nein. Liegt die beste 2δ vorn (k = 10, δ = 0,25): richtige Wahl 47, Wert 64. Treppe mit Stufe 2δ (k = 10, δ = 0,1): 136 gegen 385. | exakt, `test_ordnen_gegenlage` |
| Gute Wahl gegen Wert an der Lkw-Abfertigung | k = 15, Schichten je Verteilung (erstes n mit 95 %): δ = 5: gute Wahl 5, Wert der gewählten 101 (neben der besten liegen 2 weitere der 15 Verteilungen weniger als 5 zurück); δ = 2: 151 gegen 603 (neben der besten 1 weitere); δ = 1: gute Wahl 151, Wert bis 1 300 nicht erreicht. | gemessen aus dem Vorrat, 20 000 Wiederholungen, `test_lkw_ordnen` |
| Die beste finden | Bei 1 300 Schichten je Verteilung trifft die richtige Wahl erst 55,2 % (gleich verteiltes Budget). | gemessen, `test_lkw_ordnen` |
| Gewinnerfluch | Mit 10 unabhängigen Schichten je Verteilung sind die gemeldeten Kosten der gewählten im Mittel 6,5 zu niedrig (Bestwert 80,5). Zwei gleich gute Varianten (unabhängige, normale Läufe gleicher Streuung): gemeldetes Mittel der gewählten 0,564 Standardfehler zu gut. | gemessen bzw. exakt, `test_lkw_ordnen`, `test_gewinnerfluch_zwei` |
| Hält Rinott seine Zusage bei normalen Läufen? | In 5 280 exakt gerechneten Lagen (k = 2 bis 25, δ = 0,25 bis 1, n0 = 5 bis 40; Streuung 1 für alle, auch mit doppelt streuender bester) war die PGS nie unter 95 % (kleinste 95,03 %); in den 2 536 Lagen mit gültiger PCS-Zusage war auch die PCS nie darunter. | exakt, `test_zusage_ueber_viele_lagen` |
| Und die PCS bei zufälligen Mitteln? | Mittel über je 200 gezogene Lagen (Mittel aus N(0, 1), n0 = 20, 15 Paare aus k und δ wie oben): PCS 77,8 bis 97,0 %, in 11 der 15 Paare unter 95 % (9 davon mehr als zwei Standardfehler); mittlere PGS mindestens 99,6 %. | exakt je Lage, `test_zufaellige_mittel` |
| Beispiel der App | k = 10, δ = 0,5, n0 = 20, ungünstigste Lage: PCS = PGS = 96,4 %, 605,8 erwartete Läufe; mit n0 = 40: 96,6 % und 561,3. | exakt, `test_beispiel_der_app` |
| Rinott an der Lkw-Abfertigung (Kosten) | 9 Zellen (k = 15: δ = 20, 10, 5, 2, 1; k = 36: δ = 20, 10, 5, 2), jeweils n0 = 20 und abgestimmt: PCS 42,8 bis 61,6 % (abgestimmt 43,6 bis 60,6 %), gute Wahl in 63 999 von 64 000 Auswahlen. Schichten je Auswahl bei k = 15 für δ = 20 / 10 / 5 / 2 / 1: abgestimmt 1 344 / 4 970 / 19 255 / 119 604 / 478 379, mit n0 = 20: 1 424 / 5 654 / 22 595 / 141 178 / 564 404. | gemessen aus dem Vorrat, 2 000 bis 4 000 Wiederholungen je Einstellung, `test_lkw_rinott` |
| Ein Negativbefund | Auch 478 379 Schichten je Auswahl (k = 15, δ = 1, abgestimmt) bringen nur PCS 60,6 %: Die zwei besten Verteilungen liegen 0,11 auseinander, bei diesem δ greift keine PCS-Zusage. | gemessen, 2 000 Wiederholungen, `test_lkw_rinott` |
| Gegenprobe mit frischen Schichten | δ = 5, n0 = 320: PCS 308 von 600 (51,3 %; Vorrat 51,9 %), 19 211 Schichten (Vorrat 19 255). δ = 2, n0 = 640: 78 von 150 (52,0 %; Vorrat 56,8 %), 119 298 Schichten (Vorrat 119 604). Die gute Wahl gelang in allen 750 frischen Auswahlen. Bei δ = 2 liegt der Standardfehler der frischen PCS (150 Wiederholungen) bei rund 4 Prozentpunkten: 52,0 gegen 56,8 % ist nur ein grober Vergleich. | gemessen, frisch simuliert, `test_frische_gegenprobe` |
| Andere Kennzahl „abgewiesene Lkw“ | k = 15, δ = 0,547 (= Abstand zur Zweitbesten): n0 = 10: PCS 3 699 von 4 000 (92,5 %; „höchstens δ“ gezählt 98,5 %); n0 = 20: 97,0 %. In 75 % der Schichten der besten wird niemand abgewiesen. | gemessen aus eigenem verschobenem Vorrat (100 000 Schichten je Verteilung), keine frische Gegenprobe, `test_andere_kennzahl` |
| Konstruierte ungünstigste Lage (Kosten) | 10 Varianten: (3,3,4) und neunmal dieselbe Besetzung mit Laderampen-Rate 5,270 statt 6 (Kosten 20 % = 16,10 höher): n0 = 10: PCS = PGS 89,7 % (2 691 von 3 000), n0 = 20: 92,6 %. | frisch simuliert, `test_konstruierte_lage` |
| Preis der unbekannten Streuung | Ungünstigste Lage, δ = 0,5, σ = 1: erwartete Rinott-Läufe / Bechhofer-Läufe für k = 5, 10, 25, 100 mit n0 = 5: 2,38 / 2,87 / 3,53 / 5,03; beim besten n0 aus 5 bis 160: 1,20 (40) / 1,19 (40) / 1,22 (40) / 1,24 (80). | exakt, `test_preis_der_streuung` |
| Verletzte Annahme | k = 10, die beste streut doppelt, Bechhofer rechnet mit 1: Bechhofer PCS 82,4 %, Rinott (n0 = 20) 96,4 %. | exakt, `test_verletzte_annahme` |
| Was kostet der Verzicht auf δ? | k = 10, ungünstigste Lage, mittlere Läufe je Auswahl. **Beim Abstand 0,5, wo auch das auf δ = 0,5 eingestellte KN zusagt**, braucht das Verfahren ohne δ mit n0 = 20 das 3,3-Fache von KN (n0 = 20): 1 077 gegen 325 Läufe (PCS 2 000 von 2 000 gegen 97,2 %). Mit n0 = 10 hängt sein Mittel am Zufalls-Seed: 1 278 (± 145), 1 834 (± 253) und 1 155 (± 98) Läufe mit den Seeds 2002, 777 und 12345, das 3,9-, 5,6- und 3,6-Fache von KN mit demselben Seed. Der Median liegt mit 980, 1 010 und 992 Läufen jeweils bei rund dem 3-Fachen des KN-Mittels. | gemessen, je 2 000 Wiederholungen, `test_ohne_delta`, `test_ohne_delta_mehrere_seeds` |
| Und beim Abstand 1? | Gegen dasselbe, auf δ = 0,5 eingestellte KN (233 Läufe) kostet der Verzicht das 1,3-Fache (ohne δ mit n0 = 20) bzw. das 1,1-Fache (mit n0 = 10). **Dieses KN ist dort vorsichtiger als nötig.** Wer δ = 1 angegeben hätte, käme mit KN auf 126 (n0 = 10, abgestimmt; PCS 98,3 %) bzw. 200 Läufe (n0 = 20; PCS 99,8 %). Dagegen kostet der Verzicht bei gleichem n0 das 2,1-Fache (beide n0 = 10) bzw. das 1,5-Fache (beide n0 = 20), über alle vier Paarungen das 1,3- bis 2,4-Fache. Dafür sagt das auf δ = 1 eingestellte KN beim Abstand 0,5 nichts mehr zu; es traf dort die beste nur in 76,9 % (n0 = 10) bzw. 78,3 % (n0 = 20) der Wiederholungen. | gemessen, 2 000 Wiederholungen, Seed 2002, `test_ohne_delta_gegen_passendes_kn` |
| Und unterhalb von δ? | Beim Abstand 0,25 / 0,125 / 0,0625 sagt das auf δ = 0,5 eingestellte KN keine PCS zu (gemessen 70,5 / 37,5 / 23,5 % bei rund 410 bis 450 Läufen). Ohne δ (n0 = 20): 99,9 / 99,6 / 99,0 % mit 4 798 / 20 913 / mindestens 88 103 Läufen; abgebrochen 0,1 / 0,4 / 10,3 % (beim Abstand 0,0625 ist das Mittel deshalb nur eine Untergrenze). Bewiesen ist die Zusage nur asymptotisch. | gemessen, 2 000 bzw. 1 000 Wiederholungen, `test_ohne_delta` |

Die Live-Werte der App (200 Wiederholungen mit dem Zufalls-Seed der Seitenleiste) weichen von den vorgerechneten ab; die App kennzeichnet vorgerechnete Werte.

## Befunde und Korrekturen gegenüber früheren Rechnungen

Vor dem Bau gab es eigene Rechnungen mit anderen Zufallsgeneratoren. Ihr Code ist nicht Teil dieses Repos, ihre Werte lassen sich hier nicht nachprüfen und stehen deshalb nicht mehr da. Alle Zahlen dieser README sind mit SplitMix64 und den Verfahren dieses Repos gemessen oder exakt gerechnet.

* **Verzicht auf δ beim Abstand 1:** Nur mit dem auf δ = 0,5 eingestellten KN verglichen, sieht der Verzicht dort billiger aus als gegen ein auf den Abstand eingestelltes KN; die Tabelle oben nennt beide.
* **Verfahren ohne δ mit n0 = 10:** Seine Mittel liegen bei drei Zufalls-Seeds weiter auseinander (1 155 bis 1 834 Läufe), als der Standardfehler des ersten Seeds allein vermuten lässt (± 145); die Tabelle nennt deshalb alle drei und den Median.
* **Voraussetzung des Verfahrens ohne δ:** Das Konferenzpapier von Fan und Hong (2014), am Text geprüft, verlangt für seine Procedure 2 (Theorem 4) unabhängige Läufe mit endlicher Varianz
  und eine eindeutig beste Variante, und beweist die Zusage nur asymptotisch (α → 0). Seine Formeln stimmen mit `asz_ohne_delta.py` überein (a = −2 ln(2α/(k−1)), Grenze √(S²(n)·[a + ln(n+1)]·(n+1))).

## Ehrliche Grenzen

* Alle Rechnungen und Messungen gelten für 95 %, ein festes k und **ohne gemeinsame Zufallszahlen**.
* Das Modell der Simulation wird als richtig genommen; eine Zusage über die Wirklichkeit gibt es nicht.
* Nichtnormale **synthetische** Läufe sind hier nicht gemessen; die Schiefe kommt nur über die Lkw-Abfertigung ins Bild.
* Die Quoten an der Lkw-Abfertigung kommen aus einem **verschobenen** Vorrat mit Zurücklegen; die frische Gegenprobe gibt es nur für δ = 5 und 2 bei k = 15, mit 600 und 150 Wiederholungen.
* k = 36 mit δ = 1 ist nicht gemessen (die App rechnet dort nur einen einzelnen Lauf). Rinott mit n0 über 640 ist nicht gemessen.
* Experiment 1 teilt das Budget gleich auf; „Wert der gewählten“ für ungleich verteiltes Budget ist nicht gemessen.
* Die Angaben zu Rinott, Bechhofer, Dudewicz/Dalal und KN stützen sich auf spätere Darstellungen: die Regeln auf das Konferenz-Tutorial von Kim und Nelson (Winter Simulation Conference 2007), die Zusagen der guten Wahl auf Eckman und Henderson (2018), das gewichtete Mittel bei Dudewicz/Dalal auf Jacobovic und Zuk (arXiv:1707.00314, Abschnitte 4.2 und 4.3).
  Eine gedruckte Tabelle für h ist nicht nachgeprüft; geprüft ist h gegen seine definierende Gleichung (unabhängige Simulation, scipy-Doppelintegral) und gegen den geschlossenen Fall k = 2, n0 = 2.

## Bewusst nicht umgesetzt

* Aussiebende Verfahren als eigenes Thema (NSGS, KN im Detail): KN erscheint nur als Vergleich.
* Verfahren mit festem Budget (OCBA und andere), Suche über große Variantenräume, gemeinsame Zufallszahlen, falsche Eingabemodelle, Nebenbedingungen.
* Dudewicz–Dalal als Verfahren: ein Satz in der App.

## Verifikation

* **Kern:** je Einheit ein Mini-Test von Hand (`tests/test_kern.py`), darunter die Rechnung eines Rinott-Laufs mit k = 3, n0 = 5 (139 Läufe; gewählt wird B, obwohl nach der ersten Stufe A vorn lag).
* **Orakel gegen die Definition** (`tests/test_oracle_zusage.py`): h in einer unabhängigen Simulation und per scipy-Doppelintegral; exakte PCS und PGS gegen Nachspielen mit Einzelbeobachtungen und gegen scipy-Quadratur; Vehikel-Wahrheit gegen einen zweiten Aufbau mit Matrixexponential;
  Rinott, KN und das Verfahren ohne δ gegen naive Schleifen auf denselben Beobachtungen; PGS nie unter 95 % in 240 zufälligen Lagen.
* **Eigenschaften und Randfälle** (`tests/test_eigenschaften_zusage.py`), **Zweig-Tests** (`tests/test_zweige.py`), **Verdikte** an den Schwellen (`tests/test_verdicts.py`).
* **Zahlen dieser README** (`tests/test_claims.py`): exakte Werte werden neu gerechnet; gemessene Werte werden mit der eingefrorenen Tabelle verglichen, deren Prüflauf eine Teilmenge neu rechnet (`tests/test_daten.py`).
* **Oberfläche:** AppTest über Presets, jede Lage und die Ränder der Regler (`tests/test_app_presets.py`), Layout, Permalink, ausgeblendete Regler, Footer, Laufzeit-Importe, Nachladen geänderter Module.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `asz_rng.py` | SplitMix64: skalar (Vorlage) und vektorisiert mit derselben Ganzzahlfolge |
| `asz_konstanten.py` | Normal- und Chi-Quadrat-Verteilung ohne scipy, Rinotts h, Bechhofers h |
| `asz_quellen.py` | Beobachtungsquellen (normal, aus dem Vorrat), Summen über Bereiche |
| `asz_rinott.py` | Rinotts Verfahren, Ergebnisprüfer |
| `asz_kn.py` | KN mit Spur je Schritt |
| `asz_ohne_delta.py` | Procedure 2 von Fan und Hong |
| `asz_exakt.py` | Exakte Wahlwahrscheinlichkeiten für normale Läufe |
| `asz_bechhofer.py` | Bechhofers Verfahren, exakt |
| `asz_ordnen.py` | Nötige Läufe für Wahl, gute Wahl, Wert |
| `asz_vehikel.py` | Lkw-Abfertigung: exakte Wahrheit, frische Simulation, Vorzeichen |
| `asz_vorrat.py` | Vorrat laden, auf die Wahrheit verschieben |
| `asz_scenario.py` | Synthetische Lagen |
| `asz_evaluation.py` | Rechnungen der App, eingefrorene Tabellen |
| `asz_verdikte.py` | Verdikte als reine Funktionen |
| `asz_visualization.py`, `asz_pdf_export.py`, `asz_format.py`, `asz_layout.py`, `asz_presets.py`, `asz_constants.py` | Diagramme, PDF, Zahlenformat, fester Kopf, Presets und Permalink, Konstanten |
| `modul_frisch.py` | Geänderte Hilfsmodule nach einem Update neu laden |
| `data/asz_vorrat.npz`, `data/asz_tabellen.json` | Eingefrorener Vorrat und vorgerechnete Messungen |
| `tools/asz_make_pool.py`, `tools/asz_make_tables.py` | Erzeuger mit `--check` |
| `tests/` | Tests |

Die vorgerechneten Messungen erzeugt `tools/asz_make_tables.py` in Teilen (Aufruf mit dem Teilnamen, zuletzt `bauen`); alle Teile zusammen brauchen auf einem Kern rund eine halbe Stunde. `--check` prüft Form, Prüfsumme und eine neu gerechnete Teilmenge.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

In der Streamlit Community Cloud wird die App mit Python 3.14 angelegt.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat 361 Tests und dauert wenige Minuten.

Gebaut mit Streamlit, Plotly, NumPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
