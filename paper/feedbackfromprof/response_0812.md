# Antworten auf Dein Feedback

Vielen Dank für die Anmerkungen. Ich habe alle im Paper umgesetzt. Unten steht zu jeder Frage die kurze Antwort und die Stelle der Änderung.

## Seite 1

**1. „Kannst Du die Teile, die trainiert wurden, benennen?“**
Trainiert werden (a) eine neue Ausgabeschicht (Scoring Head) auf dem eingefrorenen Modell und (b) in einer Variante zusätzlich LoRA-Adapter im Sprachmodell. Der Vision Encoder wird nie trainiert. *(Abstract)*

**2. MammalNet-Satz: „Verstehe ich nicht …“**
Gemeint ist: Der Genauigkeitsvorteil von VideoJev gegenüber dem generativen Basismodell zeigt sich auf Animal Kingdom, aber nicht auf MammalNet, einem zweiten Datensatz mit 12 groben Säugetier-Verhaltensweisen. Dort ist das Basismodell leicht besser (Top-1 70,6 vs. 67,9). *(Abstract)*

**3. „VideoJev's own candidate scorer is one such head“: „Was genau heißt das?“**
VideoJev bringt selbst schon eine solche Ausgabeschicht mit. Ich verwende sie zuerst unverändert (Zero-shot) und trainiere sie später auf Tierverhalten nach, als einen von drei Heads. *(Einleitung)*

**4. „Die Frage evtl. motivieren“ (Q3)**
Ergänzt: Gelabelte Verhaltensdaten sind teuer, deshalb will man zuerst wissen, was ein Modell ohne Training leistet. Video-LLMs antworten üblicherweise in Text, VideoJev liest die Scores dagegen direkt aus den Hidden States. *(Einleitung, Q3)*

## Seite 2

**5. „leaves on the table“ klingt umgangssprachlich**
Neu: „to measure how much accuracy is lost by keeping the backbone frozen“. *(Beitrag 1)*

**6. „Was sind das für Layer? Quellenangabe“**
Es sind lineare Layer: y = Wx + b, mit gelernter Matrix W und gelerntem Vektor b, ohne Nichtlinearität und ohne Attention. Der größte Head hat drei davon: zwei Projektionen im VideoJev-Scorer und einen Layer mit einem Ausgang pro Verhalten. Quelle: Goodfellow, Bengio, Courville, *Deep Learning*, 2016, Kap. 6. *(Abschnitt 3)*

## Seite 3

**7. „Was ist h_d und h_c?“**
Ein Hidden State ist der Vektor (2560 Zahlen), den das Modell für ein Token berechnet. h_d ist der State am Token `<|decide|>` (einer pro Frage). h_c ist der State am Marker hinter dem Namen von Verhalten c (einer pro Verhalten). *(Abschnitt 3.1)*

**8. „Ist die Formel von Dir? Wenn nicht, Quelle angeben.“**
Sie ist nicht von mir. Es ist Gleichung (1) aus dem VideoJev-Paper (Zhu et al., arXiv:2610.18615, Abschnitt 2.1), in kürzerer Notation. Das steht jetzt direkt vor der Formel. *(Abschnitt 3.1)*

**9. „trailing period“: „Was meinst Du damit?“**
An jeden Namen wird ein Punkt angehängt („Flying.“). Die alte Formulierung war unklar. *(Abschnitt 3.2)*

## Seite 4

**10. „Unterschied zwischen den ersten beiden, und wie verbindet man beides?“**
- Der **VideoJev-Scorer** vergleicht zwei States dieses Clips: den der Frage und den von „Eating“. Er hat für alle Verhalten dieselben Gewichte.
- Die **Linear Probe** liest nur den State der Frage und wendet darauf eigene, für „Eating“ gelernte Gewichte an.
- Der **Hybrid** berechnet beide Zahlen und addiert sie. Beide Teile werden gemeinsam auf der Summe trainiert.

Abbildung 3 habe ich so neu gezeichnet. *(Abbildung 3, Abschnitt 3.3)*

**11. „Does Fig. 2 explain a linear probe?“**
Nein. Abbildung 2 zeigt nur, was jeder State sehen kann. Die Probe ist in Abbildung 3 dargestellt. Darauf weist der Text jetzt hin. *(Abschnitt 3.1)*

**12. „Was ist ein linearer Layer?“**
Siehe Frage 6. Eine Linear Probe ist ein einzelner solcher Layer, trainiert auf den Hidden States eines eingefrorenen Modells.

**13. „Score oder was meinst Du mit direction?“**
Gemeint waren eigene Gewichte pro Verhalten: Score = w_c · h_d + b_c. Das Wort „direction“ habe ich ersetzt.

**14. „Warum musstest Du ihn dann retrainieren?“**
Er *kann* jeden Namen annehmen, das heißt aber nicht, dass er ihn gut bewertet. Die veröffentlichten Gewichte wurden auf Temporal Grounding und Multiple-Choice-Fragen gelernt, nicht auf Tierverhalten. Nach dem Retraining steigt die Per-class mAP auf dem Testsplit von 21,6 auf 35,1.

**15. „Mit welchen Daten wurde retrainiert?“**
Mit den Trainingsclips von Animal Kingdom: 21.587 Clips mit ihren Verhaltenslabels. Der Rest des offiziellen Trainingssplits (2.417 Clips) dient als Validierung. *(Abschnitt 3.3)*

**16. „instead of the expected 14 %“: „Was meinst Du damit?“**
Diesen Vergleich habe ich gestrichen. Die 14 % (20/140) gelten nur, wenn jeder Clip seine eigene zufällige Reihenfolge bekommt. In diesem Experiment war jede Reihenfolge aber für alle Clips gleich, die ersten 20 Plätze enthielten also immer dieselben 20 Verhalten; 14 % war daher nicht der richtige Vergleichswert. Außerdem ließ sich der Messwert nicht mehr vollständig aus den gespeicherten Ergebnissen nachvollziehen. Dass die Reihenfolge eine Rolle spielt, stützt sich jetzt nur auf die zweite Messung: Das Top-1-Verhalten stimmt zwischen zwei Reihenfolgen nur bei 49,6 % der Clips überein. *(Abschnitt 3.2)*

## Seite 5

**17. „Warum hast Du Thinking disabled? Macht VideoJev das auch?“**
Beim Thinking-Modus schreibt das Modell vor der Antwort eine Begründung. Ich bewerte jeden Namen als unmittelbare Antwort; eine Begründung würde zusätzliche Zeit kosten und für jeden Clip einen anderen Kontext erzeugen. VideoJev generiert gar keinen Text: Sein veröffentlichter Processor öffnet keinen Antwort-Turn, es gibt also auch keinen Denkschritt. *(Abschnitt 3.5)*

**18. „Was meinst Du damit?“ (Testsplit und MammalNet-Teilmenge)**
- Nur 127 der 140 Verhalten kommen in mindestens einem Testclip vor. Für die übrigen 13 lässt sich keine Average Precision berechnen.
- Von MammalNet habe ich nur die ersten 70 GB des Videoarchivs heruntergeladen und die Testclips verwendet, die darin lagen. Es ist also keine Zufallsstichprobe. *(Abschnitt 4)*

## Weitere Änderungen

- Ich hatte geschrieben, beide Modelle bekämen denselben Prompt. Das stimmt nicht ganz: Das generative Modell erhält die Namen ohne Punkt und eine zusätzliche Anweisung. Jetzt heißt es „dieselben Frames, Frage und Namensreihenfolge“.
- Wegen der Ergänzungen habe ich Wiederholungen gekürzt, vor allem in der Bildunterschrift zu Abbildung 2, im Methodenteil und im Fazit.
