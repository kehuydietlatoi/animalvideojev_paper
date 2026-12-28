# Replies to your feedback

Thank you for the comments. I have addressed all of them in the paper. Below is a short answer to each question and where the change is.

## Page 1

**1. "Can you name the parts that were trained?"**
The trained parts are (a) a new output layer (scoring head) on top of the frozen model and (b), in one variant, LoRA adapters in the language model as well. The vision encoder is never trained. *(Abstract)*

**2. MammalNet sentence: "I don't understand this …"**
The meaning is: VideoJev's accuracy advantage over its generative base model shows up on Animal Kingdom, but not on MammalNet, a second dataset with 12 broad mammal behaviours. There the base model is slightly better (top-1 70.6 vs. 67.9). *(Abstract)*

**3. "VideoJev's own candidate scorer is one such head": "What exactly does that mean?"**
VideoJev already comes with such an output layer. I first use it unchanged (zero-shot) and later retrain it on animal behaviour, as one of three heads. *(Introduction)*

**4. "Maybe motivate the question" (Q3)**
Added: labelled behaviour data are costly, so one first wants to know what a model offers without training. Video LLMs usually answer in text, whereas VideoJev reads its scores directly from hidden states. *(Introduction, Q3)*

## Page 2

**5. "leaves on the table" sounds colloquial**
Now: "to measure how much accuracy is lost by keeping the backbone frozen". *(Contribution 1)*

**6. "What kind of layers are these? Give a source."**
They are linear layers: y = Wx + b, with a learned matrix W and a learned vector b, no non-linearity and no attention. The largest head has three of them: two projections in the VideoJev scorer and one layer with an output per behaviour. Source: Goodfellow, Bengio, Courville, *Deep Learning*, 2016, Ch. 6. *(Section 3)*

## Page 3

**7. "What are h_d and h_c?"**
A hidden state is the vector (2560 numbers) that the model computes for one token. h_d is the state at the `<|decide|>` token (one per question). h_c is the state at the marker after the name of behaviour c (one per behaviour). *(Section 3.1)*

**8. "Is the formula yours? If not, give the source."**
It is not mine. It is Equation (1) of the VideoJev paper (Zhu et al., arXiv:2610.18615, Section 2.1), in shorter notation. This is now stated directly before the formula. *(Section 3.1)*

**9. "trailing period": "What do you mean by this?"**
A period is appended to each name ("Flying."). The old wording was unclear. *(Section 3.2)*

## Page 4

**10. "What is the difference between the first two, and how can the two be combined?"**
- The **VideoJev scorer** compares two states of this clip: that of the question and that of "Eating". It uses the same weights for all behaviours.
- The **linear probe** reads only the question state and applies its own weights, learned for "Eating".
- The **hybrid** computes both numbers and adds them. Both parts are trained together on the sum.

I redrew Figure 3 to show this. *(Figure 3, Section 3.3)*

**11. "Does Fig. 2 explain a linear probe?"**
No. Figure 2 only shows what each state can see. The probe is drawn in Figure 3, and the text now says so. *(Section 3.1)*

**12. "What is a linear layer?"**
See question 6. A linear probe is a single such layer, trained on the hidden states of a frozen model.

**13. "Score, or what do you mean by direction?"**
I meant separate weights for each behaviour: score = w_c · h_d + b_c. I replaced the word "direction".

**14. "Why did you have to retrain it, then?"**
It *can* take any name, but that does not mean it scores it well. The released weights were learned on temporal grounding and multiple-choice questions, not on animal behaviour. Retraining raises per-class mAP on the test split from 21.6 to 35.1.

**15. "What data was it retrained on?"**
On the Animal Kingdom training clips: 21,587 clips with their behaviour labels. The rest of the official training split (2,417 clips) is used for validation. *(Section 3.3)*

**16. "instead of the expected 14%": "What do you mean by this?"**
I removed this comparison. The 14% (20/140) only holds if each clip gets its own random order. In this experiment, each order was the same for all clips, so the first 20 positions always held the same 20 behaviours, and 14% was not the right reference. In addition, the measured value could no longer be fully traced to the saved results. The point that the order matters now rests only on the other measurement: the top-1 behaviour agrees between two orders on only 49.6% of clips. *(Section 3.2)*

## Page 5

**17. "Why did you disable thinking? Does VideoJev do that too?"**
In thinking mode the model writes out its reasoning before answering. I score each name as the immediate answer; reasoning text would cost extra time and create a different context for every clip. VideoJev generates no text at all: its released processor opens no answer turn, so there is no reasoning step either. *(Section 3.5)*

**18. "What do you mean by this?" (test split and MammalNet subset)**
- Only 127 of the 140 behaviours occur in at least one test clip. For the other 13, average precision cannot be computed.
- For MammalNet, I downloaded only the first 70 GB of the video archive and used the test clips that were in it. So it is not a random sample. *(Section 4)*

## Other changes

- I had written that both models get the same prompt. That is not quite right: the generative model receives the names without the period, plus an extra instruction. The paper now says "the same frames, question and name order".
- To make room for the additions, I cut repeated text, mainly in the Figure 2 caption, the method section and the conclusion.
