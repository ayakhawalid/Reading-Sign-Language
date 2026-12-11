# Defense preparation

Internal document. Questions an examiner could ask in the oral defense, each with where the answer lives. No answers here: answer them out loud, in your own words, then check against the pointers. "Part A" means `planning/TEXTBOOK.md` Part A; "S1/S2/S3" means `reports/stage1|2|3/body.tex`.

How to rehearse: one of you asks, the other answers without notes, then swap. Mark a question done only when both of you can answer it and point to the number or figure that backs the answer up.

## The data and the split

1. What is one row of the CSV, and how does it become the input to each of the three models? (Part A A.2; S1 Data exploration)
2. Why are there 24 classes and not 26? (Part A A.1; S1 Data exploration)
3. Why did you not use a random 80/20 validation split? What would it have done to your validation accuracy? (Part A A.6; S1 Self-check "Random validation split versus the official test set"; S1 Data exploration; TEXTBOOK C-2)
4. How did you find the near-duplicate groups, and how did you choose the threshold? (TEXTBOOK C-2; S1 Data exploration, `dup_threshold_sweep.pdf`)
5. Why is the official test set evaluated only once per stage? What would go wrong if you tuned on it? (Part A A.6; AGENTS.md Section 6)
6. Why only `x / 255` and no standardisation? (PRD D-5; Part A A.2)

## Stage 1: softmax on raw pixels

7. Write the softmax model for one image. How many parameters does it have? (Part A A.3)
8. What does cross-entropy loss measure, and why not just count mistakes? (Part A A.4)
9. What does `C` do, and how does your C sweep show underfitting and overfitting? (Part A A.5; S1 Results)
10. Walk us through one weight image. What do red and blue mean, and what does the classifier "look at"? (Part A A.3; S1 Weight images; S1 Self-check "Weight vector of one class as a 28x28 image")
11. Which letters are confused most, and why those pairs? (Part A A.7; S1 Confusions)
12. Why is a hand shifted by 2 pixels a very different input for this model? (Part A A.8; S1 Self-check "Why a 2-pixel shift is a very different input")

## Stage 2: PCA

13. What does PCA compute, step by step? Why must it be fitted on the training images only? (Part A A.9; S2 Self-check "Why PCA must be fitted on the training images only")
14. What is the explained variance ratio, and what does the cumulative curve tell you? (Part A A.9; S2 Components)
15. What does the first eigen-hand show, and why is it all one sign? What do the later ones show? (Part A A.9; S2 Self-check "What the first eigen-hand should look like"; S2 Components)
16. How did you choose `k`? Why not pick the `k` that keeps 95% of the variance? (PRD D-10; S2 Number of components)
17. Explained variance keeps rising after k = 150, but accuracy does not. Why? (Part A A.9; S2 Number of components)
18. Can a linear projection make classes more linearly separable? Then how can PCA still help? (S2 Self-check "Why a linear projection cannot increase linear separability, and how it can still help")
19. Why does the PCA classifier train so much faster? Is the comparison fair if you include the time to fit PCA? (S2 Number of components; `s2_k_sweep.tex`)
20. Does PCA remove noise? What exactly happens to Gaussian noise when you project onto 150 of 784 directions? (Part A A.14; S2 Noise; TEXTBOOK C-5)

## Stage 3: the CNN

21. Draw the network and give the shape of the data after every layer. (Part A A.10-A.12; S3 Training)
22. Count the parameters of conv1, conv2 and the linear layer by hand. Why does a conv layer have so few compared with a fully connected one? (S3 Self-check "Parameters of a convolutional layer versus a fully connected layer")
23. What does max pooling do, and why does it make the network less sensitive to small shifts? (Part A A.11; S3 Self-check "Why convolution and pooling are less sensitive to a small shift")
24. Why is the last layer of the CNN "Stage 1 again"? (Part A A.12)
25. What are an epoch, a mini-batch and the learning rate? How did early stopping choose the epoch, and what do the curves show? (Part A A.13; S3 Training; S3 Self-check "Recognising overfitting from the training and validation curves"; `s3_training.tex`)
26. Why do you need `torch.use_deterministic_algorithms` and a fixed seed, and why can the CNN result still differ slightly between computers? (AGENTS.md Section 6; TEXTBOOK B.4)
27. What do the two feature-space plots and the silhouette scores show? Why did you not rely on the scatter plot alone? (PRD D-12; S3 Learned feature space; `s3_silhouette.tex`)
28. The CNN loses the most accuracy in absolute points under shifts. Why do you still call it the most robust? Which measure is fairer and why? (S3 Robustness; TEXTBOOK C-6; `s3_shift_relative.tex`)
29. Why does the CNN still fail at 3-pixel shifts? What would you change if you were allowed to? (Part A A.11, A.14; S3 Robustness)

## The whole project

30. Tell the story in two minutes: what each stage answered and how that answer led to the next question. (Part A A.15; final report "The full story")
31. Where did your predictions turn out wrong, and what did you learn from it? (S1/S2/S3 Prediction vs. result)
32. Which parts did AI help with, and which are your own? How did you check what the AI produced? (S1/S2/S3 AI-use note; PRD D-14, D-15; `AGENTS.md` Section 3)
33. If you photographed your own hand, how did the CNN do, and why is it worse than on the test set? (S3 own-hands paragraph, once written; PRD Phase 5 risk register)
34. How would someone reproduce every number in your reports from scratch? (README; AGENTS.md Section 6; TEXTBOOK B.4)
