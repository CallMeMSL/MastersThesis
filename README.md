# MastersThesis
Stuff for my Master's Thesis.


TODOs:  
-Masterarbeit anmelden. https://www.uni-bielefeld.de/fakultaeten/technische-fakultaet/fakultaet/formulare/downloads/Formular_Ausgabe_Abschlussarbeit.pdf  
-Finish up data processing  
-analyzing dataset (maybe using available papers which have done this)  
-implementing the advanced transformer architecture from ?(don't have the link anymore please fill in)  

Maybes:  
-looking at better loss https://arxiv.org/pdf/2301.08243.pdf https://www.youtube.com/watch?v=7UkJPwz_N_0&ab_channel=YannicKilcher or Masked token modeling  
-  

Summary:  
TypeNet: https://arxiv.org/abs/2101.05570  
Das ist das LSTM Netz das ich implementiert habe und die Ergebnisse validieren konnte. Das Paper stellt viele Schlüsselkonzepte der Problemdomäne vor und ich würde ein gesamtes lesen empfehlen.

Two-Stream Convolution Augmented Transformer for Human Activity Recognition: https://ojs.aaai.org/index.php/AAAI/article/view/16103 und https://github.com/windofshadow/THAT
Das Paper etablierte die Grundtransformerarchitektur auf die die beiden folgenden aufbauen. Der Teil zu den Gaussian Range Embeddings ist auch ausführlicher als in den anderen Papern. Der Exploring Transformers code hat den GRE Code aus diesem Repo copiert.

Mobile Keystroke Biometrics Using Transformers: https://arxiv.org/abs/2207.07596
Vorversion vom TypeFormer. Ist näher an dem Code von ExploringTransformers dran. Man erkennt sehr schnell das sie für das TypeFormer paper dieses einfach nur verändert haben.

TypeFormer: https://arxiv.org/abs/2212.13075
SOTA. Das paper hat allerdings meiner Meinung nach noch einige Ungereimtheiten. Über die werden wir bestimmt noch im Laufe der Arbeit zu sprechen kommen.

Exploring Transformers: https://www.sciencedirect.com/science/article/pii/S003132032300496X und https://github.com/BiDAlab/ExploringTransformers/tree/main
Interessante Case Study die mit Code, der sehr ähnlich zu den beiden oberen Papern sein sollte. Ich persönlich finde das die implementierung nicht 100% zu den in dem Paper beschriebenen Modellen passt.

Auch interessant:
Der Datensatz: https://userinterfaces.aalto.fi/136Mkeystrokes/ Das Paper analysiert den Datensatz sehr ausführlich.
Keystroke Verification Challenge: https://codalab.lisn.upsaclay.fr/competitions/14063


Ziel der Arbeit:

Zu beginn soll ein simpler Transformer (Encoder) zu Keystroke verification verwendet werden. Dieser wird dann schritt für schritt um neue Komponenten erweitert werden, bis das Typeformer model erreicht wird. Jeder dieser Schritte wird ausführlich evaluiert. Zusätzlich sollen die dabei entstandenen Models auf den Umgang mit möglichst kurzen Eingabesequenzen optimiert werden.
