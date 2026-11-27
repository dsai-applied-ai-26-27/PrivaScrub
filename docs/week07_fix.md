
# Fixes to week 7 feedback

Provided fixes to the adressed problems from the original week 6 handout

## The 5-Step Pipeline Chain (Input to Final Rate)

1. **Input (SUN RGB-D)**: We take an indoor room photo from the SUN RGB-D validation split.

2. **Segmentation (U-Net)**: We pass the room photo through our trained U-Net model to output a binary mask of the window frame.

3. **Composite (CIM-WV)**: We take a real-world city view from the CIM-WV dataset (which contains the recognizable building/sky views) and "glue" it into the window mask area of the SUN RGB-D room. This creates a realistic privacy-threat image.

4. **Defense (Blurring)**: We apply Gaussian Blur exclusively to the composited window area. The rest of the indoor room remains sharp.

5. **Attack & Evaluation (Real-ESRGAN + Human Study)**: We apply Real-ESRGAN to the blurred window area to simulate the enhancement attack. We then show this final image to human raters to calculate the Location Recognizability Rate (LRR).

## Data cards

Proper citation provided and picked a new backup dataset. All work done [here](../data/readme.md)


## Primary metric

To ensure the project evaluates the privacy outcome rather than just the AI model's accuracy, we are separating our metrics into primary and supporting roles.

*   **Primary Metric:** **Location Recognizability Rate (LRR)**. This measures the core privacy threat (whether a human can identify the location after the attack). 
*   **Supporting Metric:** **Window Segmentation IoU**. This measures the technical accuracy of the AI component (the U-Net).

**The Baseline (Proving the AI adds value):**
To prove that our trained U-Net is necessary and outperforms simple heuristics, we will compare it against a **Bright-Region Threshold Baseline**. 
*   *How it works:* Convert the indoor room image to grayscale, apply a high-intensity threshold (e.g., >200), and take the largest connected component as the "window" bounding box. 
*   *Evaluation:* We will compare the IoU of this naive threshold against our trained U-Net. The U-Net must outperform this baseline to justify its complexity.


## Rating Design (Human Study Protocol)

The initial plan to show raters the original image first was flawed, as it primed them with the answer. We are switching to a **4-Alternative Forced Choice (4-AFC)** design to establish a rigorous statistical chance level.

**The Protocol:**
1.  **The Candidate Pool:** For each of the 20–30 test scenes, we will select 1 correct original room photo and 3 random distractor room photos.
2.  **The Task:** The rater is shown the "Attacked" image and four candidate original photos (labeled A, B, C, D). They must guess which room the view belongs to. (Chance = 25%).
3.  **The Attack Conditions:** To isolate the specific contribution of the AI model, each window view will be tested under three conditions:
    *   *Condition 1:* **Gaussian Blur only** (The defense).
    *   *Condition 2:* **Blur + Bicubic Upscaling** (The naive/dumb attack using standard OpenCV `cv2.resize`).
    *   *Condition 3:* **Blur + Real-ESRGAN** (The AI/smart attack).

**Goal:** If Condition 3 yields a significantly higher recognition rate than Condition 2, we prove that AI enhancement poses a unique, severe threat that basic upscaling does not. A null result (where the AI doesn't help) is also a scientifically valid finding.

## Data Splits (preventing leakage)

**SUN RGB-D** contains multiple frames taken from the exact same physical room during a single scanning session. A random image-based split would cause severe data leakage (putting the same desk/window in both train and validation), leading to artificially inflated IoU scores.

**The Solution: Scene-Based Split**
We will group the dataset by **Scene/Room ID** before splitting.
* All images belonging to `room_001` will go entirely into the `train` set.
* All images belonging to `room_002` will go entirely into the `val` set.

This guarantees the model is evaluated on rooms it has never seen before, providing an honest measure of its generalization capability.
