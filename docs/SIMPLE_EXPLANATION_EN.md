# NeuroWave explained simply

## What is it?

- NeuroWave is a laboratory on screen for studying wireless communications.
- One transmitter sends the messages of two users at the same time.
- User 1 is far away: his message is weaker, in 64-QAM.
- User 2 is nearby: his message is stronger, in 256-QAM.
- The idea: share the same frequency for two people at once.
- The screen does not show invented drawings: every number comes from a real simulation.

## How to use the platform

- First start the backend, then the website (the commands are in the README).
- Go to **Simulation Studio**: this is the main board.
- You see the path of the signal: source → modulation → power → channel → receiver.
- In the bottom bar, choose User 1, User 2 and the power.
- Click a block in the diagram to change its settings.
- Press **Run simulation** to start the calculation.
- Then look at the Signal, Channel, SIC and Performance screens.

## The two users

- Recommended setting: User 1 in 64-QAM, User 2 in 256-QAM.
- The power is shared between them: a lot for User 1, a little for User 2.
- The recommended split is 0.9844 for User 1 and 0.0156 for User 2.
- If you put 0.8 for User 1, the classic system almost always breaks.
- The α₁ slider in the Designer shows this sharing simply.

## The two ways to decode

- **Classic method (SIC)**: receiver 2 first decodes the message of User 1.
- Then it rebuilds that message, subtracts it, and decodes its own message.
- If the first step makes a mistake, the second step inherits the error.
- **Deep Learning method (AxisNet)**: a neural network learns to decode directly.
- It looks at the received signal and guesses the sent bits.
- In the Studio, enable the SIC block **and** the DL block, then run the simulation.

## How to compare the two methods

- After the calculation, go to **Signal Visualization** or **Performance**.
- Look at the BER table: the smaller the BER, the better the decoding.
- BER is simply the share of wrong bits.
- With the recommended setting (0.9844), both methods are almost equal and very good.
- With the 0.8 setting, SIC stays stuck with many errors.
- With that same 0.8 setting, AxisNet keeps working well.

## Which detector is the best?

- With the recommended setting: a tie — both are at the maximum possible level.
- With the 0.8 setting: **AxisNet wins by a large margin**.
- So the best detector overall is **AxisNet**.
- But SIC is still useful: it is simple, fast, and perfect when the power is set correctly.

## What you see on the screen

- **Overview**: the home screen, with the main results already measured.
- **Simulation Studio**: the diagram of the system, which you can move and adjust.
- **NOMA Designer**: all settings of both users in one place.
- **Signal Visualization**: the points of the signal, before and after reception.
- **Channel Laboratory**: how the channel weakens and rotates the signal.
- **SIC Visualization**: the 7 steps of classic decoding, one by one.
- **Deep Learning Studio**: the neural network seen from inside, with its real numbers.
- **Training Center**: start the training of the network and follow its progress.
- **Performance**: the BER curves of both methods, to compare quickly.
- **Experiment Manager**: save your experiments to find them again.
- **Reports**: produce a small report with your results.
- **Documentation**: simple explanations, at three difficulty levels.

## To remember

- Two users, one transmitter, one shared signal.
- The power sharing is the most important setting.
- Well set: classic and Deep Learning are equal and excellent.
- Badly set: the classic fails, Deep Learning saves the day.
- Everything on the screen comes from a real calculation, never from an invention.

## Deep Learning: the AxisNet model in detail (simple)

### The model used

- The model is called **AxisNet**.
- It is a small neural network: **58,551 parameters** (about 59,000 adjustable numbers).
- Its input is simple: the equalized signal (real part and imaginary part) + the SNR.
- It must be given the estimated channel (CSI), like the classic receiver — otherwise the signal rotates at random and says almost nothing (a no-CSI model stays at chance, BER ≈ 0.5: this is verified by a test).
- It outputs **14 answers**: 6 bits for User 1 and 8 bits for User 2.
- Each answer says whether the bit is rather 0 or rather 1.
- The model code is in `neurowave/dl/models.py` (classes `AxisNet`, `FourierEmbedding`, `FiLMBlock`).

### First idea: one network for both rails

- The signal has two parts: the real part (I) and the imaginary part (Q).
- AxisNet uses **the same small network for both parts**.
- Advantage: twice as many examples to learn from, and a smaller model.

### Second idea: waves for the fine details

- For User 2 (256-QAM), the answers change **very quickly** when the signal moves a little.
- A classic network learns these details very slowly.
- AxisNet therefore adds **sin/cos functions** (24 frequencies, from slow to very fast).
- These frequencies adjust themselves during learning: the network learns where to look closely.
- Without this help (the "no Fourier" version), the result is a little worse.
- With it, AxisNet reaches the best possible performance (the theoretical MAP bound).

### Third idea: the network adapts to the noise

- When the SNR is low, the signal is dirty: the network stays cautious.
- When the SNR is high, the signal is clean: the network decides firmly.
- So the SNR enters the network and adjusts its internal layers (the "FiLM" mechanism).
- In practice: 3 blocks of 128 neurons, each one adjusted by the SNR.

### How it was trained

- The dataset is **simulated**: 1,000,000 received signals, with the true bits next to them.
- The SNR goes from 0 to 60 dB, drawn at random; the signal comes at random from receiver 1 or 2.
- Split: 800,000 to learn, 100,000 to check, 100,000 for the final test.
- Training: 20 passes over the data, in small groups of 2,048.
- Adjustment method: Adam, speed 0.002 decreasing slowly.
- Error measured: binary cross-entropy, added over the 14 bits.
- Automatic stop if checking no longer improves; the best weights are kept.
- Observed time: about **17 minutes** on the computer used.
- The trained model is in `models/main/axisnet.pt`, with its history in `axisnet.json`.
- The training code is in `neurowave/dl/train.py` and `scripts/part3_train_dl.py`.

### Its performance, in measured numbers

- Recommended setting (α₁ = 0.9844), at 60 dB: BER ≈ 0.00013 (User 1) and 0.0015 (User 2).
- This is **identical to classic SIC** and to the theoretical optimum.
- 0.8 setting (the hard case), at 60 dB: AxisNet ≈ 0.088 / 0.120, against SIC ≈ 0.28 / 0.33.
- Cost: about 31 microseconds per symbol, against less than 1 for SIC — about 30 times slower.
- The small MLP from the specification (2×64) cannot learn User 2 (BER stuck ≈ 0.46).
- DeepSIC (the other idea: classify 64 then 256 symbols) is bigger (157,888 parameters) and worse than AxisNet.

### In one sentence

- AxisNet = one small network shared by both rails, helped by sin/cos waves for the fine details, adapting to the noise level — trained on 1 million simulated examples, it reaches the best theoretical performance.
