# Literature and Background Notes (verified)

Project: *Detecting Fake Products via Image Capture Using Multi-Scale Visual Features*
Compiled: 27-Nov-2026. Every number below was checked against the cited source on that date, unless it is explicitly marked **[UNVERIFIED]** or **[SECONDARY]**. [SECONDARY] means the figure was read in a reputable news or professional write-up of a report, not in the report itself.

---

## 1. Counterfeit market statistics

### 1.1 OECD/EUIPO, *Mapping Global Trade in Fakes 2025* (latest edition; data year 2021)
All figures below were read directly from the full report PDF [1].

- **Global value.** In 2021, global trade in counterfeit goods was worth about **USD 467 billion**, or **2.3% of total global imports**. The 2019 estimate was USD 464 billion, which was 2.5% of world trade. The absolute value therefore rose slightly while the share fell [1, Executive summary and Sec. 2].
- **COVID dip.** In 2020 counterfeit trade fell to *just under USD 320 billion*, about 2% of global trade, and recovered in 2021 [1, Sec. 2].
- **EU.** Imports of fakes into the EU were estimated at up to **USD 117 billion (EUR 98.9 billion)**, or **4.7% of EU imports**, in 2021. The 2019 figure was USD 134 billion (EUR 119 billion), or 5.8% [1, Sec. 4.3].
  - Note: some news outlets give "USD 99 billion" for the EU. That number is the EUR figure (EUR 98.9 billion) mislabelled as USD. Cite USD 117 billion / EUR 98.9 billion.
- **Sectors.** Counterfeiting affects *nearly 50 of the 96 product categories*. The top targets are clothing, footwear, leather goods and electronics [1, Exec. summary].
  - In 2020-21, **clothing accounted for 21.6% and footwear for 21.4% of all customs seizures**, followed by leather goods and electronics [1, Sec. 2].
  - **By seized value**, watches (23%) and footwear (15%) led. In 2017-19 the leaders were watches (25%) and leather articles (17%) [1, Sec. 2].
  - The GTRIC-p propensity index ranks *footwear, clothing, leather items and tobacco* as the industries most vulnerable to counterfeiting in 2020-21 [1, Table 2.2].
  - Caution: a magazine summary says "clothing, footwear and leather goods = 62%". The report text does not state that number. The only 62% in the report is China's share (see below), so do not use "62%" for sectors.
- **Provenance.**
  - China accounts for 45% of all reported seizures. China and Hong Kong (China) accounted for **47% and 27% of the total seized value** respectively [1, Sec. 2.1.2].
  - Overall, *approximately 62% of the counterfeit items seized* originated in China or were routed through Hong Kong (China) [1, Conclusions].
  - For counterfeit **footwear**, China, Türkiye and Hong Kong (China) were the origin of nearly 83% of seized shoes and 94% of seized value [1, Sec. 3.2].
  - For EU-bound fakes, more than half came from China, followed by Türkiye (22%) and Hong Kong (China) (12%) [1, Sec. 4].
  - The GTRIC index names Bangladesh, Lebanon, Syria and Türkiye as key sources of counterfeit clothing [1, Exec. summary].
- **Distribution channel (relevant to small-item goods such as socks).**
  - Postal shipping dominates. In 2020-21, **shipments of fewer than ten items made up 79% of seizures**, up from 61% in 2017-19 [1, Exec. summary].
  - For footwear, about 70% of seized items travelled by post. In 90% of footwear seizures the shipment held fewer than ten items, and more than 67% held a single item [1, Sec. 3.2.2].
- **Authentication features are themselves counterfeited.** **20% of all seizures** involved packaging, labels and other authentication components, *such as holograms or QR codes*. These parts are shipped separately for "localised" assembly near the end market [1, Sec. 2.1]. This finding directly supports Section 3 below.
- **Health and safety.**
  - The report notes *a worrying increase in the trade of dangerous goods such as counterfeit automotive parts and pharmaceuticals* [1, Exec. summary].
  - It singles out cosmetics, pharmaceuticals and automotive parts, citing counterfeit airbags installed unknowingly by garages as a life-threatening example [1, Conclusions].
- **Method note.** The estimates come from 2021 customs-seizure data and the GTRIC econometric method. The model is calibrated on the assumption, taken from enforcement interviews, that about 27% of footwear shipments from China are counterfeit [1, Sec. 2]. The figures are therefore upper-bound estimates ("up to"), not direct counts.

### 1.2 EUIPO consumer and economic-impact studies
- **IP Perception 2023** (EUIPO; 25,824 online interviews with EU residents aged 15 and over; published 12 June 2023) [2], [3]:
  - **13% of Europeans** said they had *intentionally* bought counterfeits in the previous 12 months. The figure was **26% among 15-24-year-olds**.
  - **39%** had wondered whether a product they bought was counterfeit. The figure was **52% among young people**.
  - Roughly **one in three** Europeans (half of 15-24-year-olds) find buying fakes acceptable when the genuine product is too expensive.
  - Country rates of intentional purchase ranged from 24% in Bulgaria to 8% in Finland [4].
  - The 39% "wondered" figure is the citable proxy for consumers being unsure of authenticity. No "misled" percentage was found.
  - [SECONDARY]: the figures come from Law Society Gazette Ireland, IPCloseup and RTÉ coverage, not from the EUIPO PDF itself.
- **Clothing-sector losses** [5] [SECONDARY], from EUIPO, *Economic impact of counterfeiting in the clothing, cosmetics and toy sectors in the EU*, Jan 2024, covering 2018-2021:
  - Clothing: about **EUR 12 billion a year of lost sales, or 5.2% of EU clothing sales**.
  - Cosmetics: EUR 3 billion (4.8%).
  - Toys: EUR 1 billion (8.7%).
  - The summary says the lost sales translate into direct job losses but gives no job count. **[UNVERIFIED]** clothing job-loss number.
- **Older EUIPO figures** for clothing, footwear and accessories (about EUR 26-28 billion a year; about 9.7% of sales; "up to 467,835 jobs across 11 sectors") came from earlier Status Reports (2019-2020) and are **[UNVERIFIED]** here. Do not mix them with the 2024 numbers because the methods differ.

### 1.3 Health and safety (non-OECD)
- WHO estimated (28 Nov 2017) that **1 in 10 medical products** in low- and middle-income countries is substandard or falsified [6].
- WHO cites modelling estimates of **72,000-169,000 child pneumonia deaths a year** from substandard or falsified antibiotics, and **116,000 (64,000-158,000) additional malaria deaths a year** in sub-Saharan Africa from substandard or falsified antimalarials [6].
- WHO itself cautions that these are indicative estimates because of data gaps.

### 1.4 India-specific figures
- **ASPA-CRISIL, *State of Counterfeiting in India 2022*** (released Jan 2023) [7] [SECONDARY]:
  - Consumers perceive **25-30% of the market** to be counterfeit. Perceived prevalence is about 30% in FMCG, apparel and agrochemicals, and 20-25% in pharma, automotive and durables.
  - **Apparel had the highest encounter rate (31%)**, followed by FMCG (28%), automotive (25%) and pharma (20%).
  - About 27% of consumers did not know a product was fake at the time of purchase.
  - The survey covered 12 cities.
- **ASPA-CRISIL, *State of Counterfeiting in India 2025*** (released 16 Mar 2026; 1,639 respondents in 9 cities) [8] [SECONDARY]:
  - **About 35%** of urban consumers encountered fakes in the past year, and **89%** had bought a counterfeit at least once.
  - **31% encountered or bought counterfeit apparel** in the last 12 months. Social-media ads were the main channel for apparel (46%).
  - Two-thirds of consumers *feel* confident they can identify a fake.
- **FICCI CASCADE and TARI, *Consuming the Illicit*** (Sep 2024) [9] [SECONDARY]:
  - India's illicit market across five industries was **INR 7,97,726 crore in 2022-23**.
  - **Textiles and apparel accounted for INR 4,03,915 crore, more than 50% of the total.**
  - Note: "illicit" here covers smuggling and tax evasion as well as counterfeiting, so say "illicit trade", not "counterfeit".

### 1.5 A frequently quoted but outdated figure
The Entrupy KDD paper [10] says counterfeiting is "nearly 7% of world trade". It attributes this to anecdotal and business reports (the Counterfeiting Intelligence Bureau). For the introduction, use OECD/EUIPO 2.3% (2021) as the authoritative figure, and mention 7% only as an older, non-official estimate if at all.

---

## 2. Entrupy

### 2.1 Sharma, Srinivasan, Kanchan and Subramanian, KDD 2017 [10]
Read from the full text. Note that there are **four** authors, including Vishal Kanchan, so the citation needs all four.

- **Premise.** Items made by the prescribed (genuine) process share microscopic surface characteristics that counterfeit processes do not reproduce.
  - The threat model looks at surfaces at **100-300x magnification with ~5 µm precision**, assumed to be an order of magnitude finer than manufacturing precision.
  - It explicitly *excludes* counterfeits made from genuine materials that come out of the real supply chain.
- **Hardware.**
  - A custom low-cost handheld "wide-FOV" microscope: **FOV of 1 cm x 1 cm at 200-300x**, compared with about 2 mm x 2 mm for a conventional microscope at that magnification.
  - Resolution is about 7 µm or better, with distortion under 1%.
  - The device streams live video over Wi-Fi to an iOS app, which uploads to a cloud classifier that returns "Authentic" or "Fake" within seconds.
  - **The 260x figure is not in the paper.** It comes from Entrupy marketing and press: "magnification of over 260x" (eeNews Europe, Jul 2017 [11]) and "magnifies objects 260 times" (Complex, Sep 2017 [12]).
- **Methods.** Two approaches were used:
  1. A bag of visual words (HOG/DSIFT/DAISY features, k-means quantisation, SVM or k-NN classifier).
  2. CNNs: an AlexNet-style 8-layer network fine-tuned from Krizhevsky weights; a variant with a smaller first-layer kernel (8, stride 2) trained from scratch; and an R-CNN region model.
- **Data.**
  - The headline "**3 million images**" *includes 50x data augmentation* (rotations, flips, translations and random 227x227 crops), so there were about 60k raw images.
  - Leather had 30,000 samples (20 types). There were 120 fabric types, 10 paper types and 10 plastic types, plus NFL jerseys (binary real/fake) and 2 types of Viagra pill. The pill data has no fakes, so it is a type-discrimination task.
  - Splits were 70/20/10, and the reported numbers are averages over 10 random splits.
  - Augmentation was applied after splitting.
- **Accuracy** (10-fold average test accuracy, per single image, bag of words vs CNN):
  - leather 93.8 vs 98.1%
  - fabric 92 vs 98.3%
  - plastic 92.5 vs 95.3%
  - paper 94.3 vs 95.1%
  - jerseys 94 vs 98.8%
  - pills 96.8 vs 98.5%
  - The summary claims "more than 95%" for SVM and **98%** for CNN per image. The abstract says "more than 98%".
- **Deployment.** First rolled out for luxury handbags, with per-region classifiers and multiple images per item. The deployment section gives no numeric field accuracy.
- **Relevance to this project.**
  - Entrupy needs dedicated microscope hardware. Our project tests whether ordinary **phone zoom at 2x-10x** carries enough texture signal.
  - Its "3M images" were heavily augmented and its splits were per image, which is exactly the setting where item-level leakage (Section 4.6) can inflate accuracy. That is a useful contrast with our item-grouped evaluation.

### 2.2 Patents (all assigned to Entrupy Inc.; read on Google Patents)
- **EP3129896B1, "Authenticating physical objects using machine learning from microscopic variations"** [13].
  - Inventors: Sharma, Subramanian, Srinivasan. Priority 2014-04-09; filed 2015-04-09; A1 published 2017-02-15; **B1 granted/published 2024-02-14**.
  - *Claim scope.* Independent claims 1 (method) and 3 (system) cover classifying a microscopic image of a physical object. The steps are:
    - receive training microscopic images labelled original or counterfeit by product specification (brand, product line, label);
    - split each image into chunks;
    - train **three classifiers**: a CNN (1-, 2- or 3-stage, chosen for accuracy), an SVM on HOG-keypoint bag of visual words with k-means, and a density-estimation anomaly detector;
    - apply them to a test image and **vote**, declaring the item original if more than one classifier says so.
  - The description repeats the KDD dataset and accuracy tables and gives an FOV of about 12 mm x 10 mm.
- **US11151583B2, "Shoe authentication device and authentication process"** [14].
  - Inventors: Sharma, Keavney, Barclay, Friesen, Raghavan, Kanchan, Grossart, Carvalho. Priority 2019-10-21; filed 2020-10-20; **granted 2021-10-19**.
  - *Claim scope.* Independent claims 1 (method), 7 (system) and 13 (computer program product) cover:
    - capturing an image of a suspect item (a shoe);
    - segmenting regions of interest with an encoder-decoder network (a ResNet34-based encoder is described);
    - measuring distances between boundary points of each region and turning them into region feature vectors, combined by early fusion;
    - comparing them with threshold measurements from a model of the authentic item, then deciding authentic or counterfeit.
  - The description includes a six-camera lightbox. A smartphone with depth/SLAM is an alternative for metric measurement.
  - The approach is **macroscopic geometry**, not microscopy.
- **EP4449351A1, "Macroscopic fingerprinting"** [15].
  - Inventors: Sangappa, Jaiswal, Yadav, Likhar, Sharma. Priority 2021-12-15 (Indian application 202121058401); filed 2022-12-15; **published 2024-10-23**; pending (PCT WO2023114435A1).
  - *Claim scope.* Independent claims 1 (method), 8 (system) and 9 (computer program product) cover:
    - registering a **reference image of a specific physical object instance**;
    - capturing or receiving a query image of a target object;
    - comparing the two and deciding authenticity from whether they match.
  - In other words, this is instance-level fingerprint matching, not class-level real-vs-fake classification.
  - Capture uses an ordinary **smartphone camera** through an app that scores blur and alignment on live preview. Matching runs in the cloud.
  - The document specifies no magnification.

### 2.3 Entrupy product facts
- **Hardware.**
  - *2017*: a proprietary handheld microscope attached to an iPhone or iPad over Wi-Fi [10], [11].
  - Press reported it was leased: "leasing starts at $299, monthly plans start at $99" (Complex, Sep 2017) [12]. eeNews reported a monthly subscription plus a one-time setup and training fee that included the microscope, and about 24 microscopic samples per item [11].
  - *Current (Nov 2026)*: Entrupy's own pages say authentication uses the **Entrupy app on a compatible iOS or Android device** [16], [17]. Whether the microscope accessory is still required for every category could not be confirmed. **[UNVERIFIED]**
- **Pricing on the official pricing page (accessed 27-Nov-2026)** [17]. The page prices plans in shared "tokens":

  | Plan | Monthly | Annual | Tokens |
  |---|---|---|---|
  | Petit | $139 | $1,499 | 25/month |
  | Moyen | $599 | $6,469 | 125/month |
  | Grand | $1,049 | $11,329 | 250/month |
  | Enterprise | Contact sales | Contact sales | Not stated |

  - Per-token cost is about $3.78-$5.60.
  - Third-party trackers quote different older prices (for example $119 per month), so cite the official page with its access date.
- **Categories (current).**
  - Bags and leather goods ("over 20 of the top bags & leather goods brands", e.g. Louis Vuitton, Chanel, Dior, Gucci, Prada, Hermès select styles), plus footwear, apparel, eyewear and jewellery [16], [17].
  - **No socks or low-cost hosiery category is advertised.**
- **Claimed accuracy (vendor claims, not independent).**
  - "Nearly 100%", "99.86 percent" and "over 99 percent" on the current site [16].
  - "As high as 98 percent on certain brands" in 2017 press [12].
  - Each authentication is "100% financially-backed for a full year" [16].

---

## 3. Why conventional anti-counterfeiting does not scale

1. **Overt tags can be removed, forged or moved to other goods.**
   - The KDD paper argues that holograms, barcodes and RFID "physically add a tag" that "can be removed, forged, potentially duplicated or replaced on other physical goods".
   - It argues that covert methods (taggants, PUFs) are expensive or hard to adopt. Manufacturers of luxury and fashion items may refuse to embed them.
   - Tag-based methods also cannot authenticate items that were never tagged [10].
2. **Authentication features are themselves counterfeited.** 20% of global seizures in 2020-21 were packaging, labels and authentication components *such as holograms or QR codes* [1].
3. **QR codes, serial numbers and tags are weak alone.**
   - The EUIPO technology guide says: "QR codes by themselves do not offer protection against copies". They need to be combined with holograms, copy-detection patterns or unique identifiers, plus a back-end platform to manage codes and scan data [18].
   - A tag's value as an authenticator "will largely depend on how securely the tag is attached to the product", so tags are most effective in combination with another technology [19].
   - Hologram cost depends on type, size and attachment method. Printing a hologram directly on the product requires changes to the production chain [20].
   - All of these must be applied *at manufacture*. A consumer holding an untagged sock gains nothing from them.
4. **RFID/NFC.** Low-cost RFID tags have limited cryptographic capability. Cloning and counterfeiting are core threats discussed in Juels' survey [21].
   - Caveat: only the survey's index terms and metadata were verified here. The detailed cloning discussion in the body was not checked against the JSAC full text. Cite generally.
   - Chips also add per-item cost, readers and a database, which is impractical for low-value goods such as socks. This is an argument, not a sourced figure.
5. **Manual expert authentication is slow, paid and does not scale.**
   - Example price list: Fashionphile's in-person service charges **$75 per item ($125 for Hermès, fine jewellery and watches)**. It takes 45 minutes for one item and 3 hours for 7-10 items, done by in-house authenticators at two flagship stores [22].
   - Entrupy's 2017 pitch positioned ML as more accurate than resellers' "manual and subjective evaluation process" [11].
   - These costs exceed the price of a pair of socks by one to two orders of magnitude. That is the gap a free phone-camera check targets.

---

## 4. Related work (bibliographic details checked against Crossref, arXiv or publisher metadata unless marked)

### 4.1 Counterfeit detection and physical "fingerprints"
- **[10]** Sharma et al., KDD 2017. Microscopy plus CNN/bag-of-words authentication. This is the closest prior work and the main contrast: special hardware versus phone zoom.
- **[23]** A. Sharma, L. Subramanian, E. A. Brewer, "PaperSpeckle: Microscopic fingerprinting of paper," *ACM CCS*, 2011, pp. 99-110. This paper is real and is cited as ref. [34] in [10]. It shows microscopic surface texture as an unclonable per-item fingerprint.
- **[24]** J. D. R. Buchanan et al., "'Fingerprinting' documents and packaging," *Nature*, vol. 436, p. 475, 2005. Laser-speckle surface authentication. It is an early proof that natural surface microstructure identifies individual items.
- **[25]** C.-W. Wong, M. Wu, "Counterfeit detection based on unclonable feature of paper using mobile camera," *IEEE TIFS*, vol. 12, no. 8, pp. 1885-1899, 2017. It shows that a *consumer phone camera* (not a microscope) can capture paper micro-texture for authentication, which directly motivates our phone-zoom approach. Related NC State news coverage is in [26].
- **[27]** T. D. Pham, C. Park, D. T. Nguyen, G. Batchuluun, K. R. Park, "Deep learning-based fake-banknote detection for the visually impaired people using visible-light images captured by smartphone cameras," *IEEE Access*, vol. 8, pp. 63144-63161, 2020. A smartphone-photo CNN counterfeit detector in another domain.
- **[28]** J. Peng, B. Zou, C. Zhu, "A two-stage deep learning framework for counterfeit luxury handbag detection in logo images," *Signal, Image and Video Processing*, vol. 17, no. 4, pp. 1439-1448, 2023 (online Sep 2022). Deep learning on ordinary photos of luxury goods, focused on logo regions rather than material texture.
- **[29]** A. Şerban, G. Ilaş, G.-C. Poruşniuc, "SpotTheFake: An initial report on a new CNN-enhanced platform for counterfeit goods detection," arXiv:2002.06735, 2020. A VGG16 transfer-learning platform for product photos. It is a non-peer-reviewed preprint, so cite it as such.

### 4.2 Texture descriptors (handcrafted baselines)
- **[30]** T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE TPAMI*, vol. 24, no. 7, pp. 971-987, 2002. The LBP features used in our handcrafted baseline.
- **[31]** R. M. Haralick, K. Shanmugam, I. Dinstein, "Textural features for image classification," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-3, no. 6, pp. 610-621, 1973. GLCM / Haralick statistics.
- **[32]** A. K. Jain, F. Farrokhnia, "Unsupervised texture segmentation using Gabor filters," *Pattern Recognition*, vol. 24, no. 12, pp. 1167-1186, 1991. A standard Gabor filter-bank texture reference.
- **[33]** M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed, A. Vedaldi, "Describing textures in the wild," *CVPR*, 2014, pp. 3606-3613. Introduces the Describable Textures Dataset (DTD).
- **[34]** M. Cimpoi, S. Maji, A. Vedaldi, "Deep filter banks for texture recognition and segmentation," *CVPR*, 2015, pp. 3828-3836. CNN features pooled orderlessly beat handcrafted texture descriptors, which justifies using pretrained CNN features for fabric texture.

### 4.3 Multi-scale features
- **[35]** T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, S. Belongie, "Feature pyramid networks for object detection," *CVPR*, 2017, pp. 2117-2125. Multi-scale feature hierarchy. Our multi-crop / multi-zoom fusion is a data-level analogue.

### 4.4 Backbones
Page numbers below are the CVF open-access ranges. IEEE Xplore paginates some CVPR proceedings differently.
- **[36]** K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016, pp. 770-778.
- **[37]** G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger, "Densely connected convolutional networks," *CVPR*, 2017, pp. 4700-4708.
- **[38]** A. Howard et al., "Searching for MobileNetV3," *ICCV*, 2019, pp. 1314-1324. A lightweight backbone for on-device inference.
- **[39]** M. Tan, Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," *ICML*, PMLR vol. 97, 2019, pp. 6105-6114.
- **[40]** Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie, "A ConvNet for the 2020s," *CVPR*, 2022, pp. 11976-11986.
- **[41]** A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," *ICLR*, 2021.
- **[42]** H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, H. Jégou, "Training data-efficient image transformers & distillation through attention," *ICML*, PMLR vol. 139, 2021, pp. 10347-10357.
- **[43]** Z. Liu et al., "Swin Transformer: Hierarchical vision transformer using shifted windows," *ICCV*, 2021, pp. 10012-10022.
- **[44]** M. Oquab et al. (26 authors), "DINOv2: Learning robust visual features without supervision," *Transactions on Machine Learning Research*, 2024; arXiv:2304.07193 (v1 Apr 2023, v2 Feb 2024). Frozen self-supervised features for our linear-probe experiments.
  - The arXiv author list and dates were verified. The TMLR venue is the standard citation but was not confirmed on OpenReview (bot-check page). **[venue UNVERIFIED]**
- **[45]** A. Radford et al., "Learning transferable visual models from natural language supervision," *ICML*, PMLR vol. 139, 2021, pp. 8748-8763. CLIP.

Bibliographic details for [35]-[43] and [45]-[46] are from well-established records and were not individually re-fetched in this session. Ojala, Haralick, Jain, Cimpoi, Geirhos, Torralba, Kapoor, Wong, Pham, Peng, Buchanan and DINOv2 were re-verified.

### 4.5 Explainability
- **[46]** R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017, pp. 618-626. Used to check whether models attend to fabric texture or to background and logo shortcuts.

### 4.6 Shortcut learning, dataset bias and leakage (central to our evaluation protocol)
- **[47]** R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, no. 11, pp. 665-673, 2020. Models exploit spurious cues such as lighting, background or capture session instead of the intended signal.
- **[48]** A. Torralba, A. A. Efros, "Unbiased look at dataset bias," *CVPR*, 2011, pp. 1521-1528. Datasets carry capture-specific signatures, and within-dataset accuracy overstates generalisation.
- **[49]** S. Kapoor, A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, art. 100804, 2023. A taxonomy of leakage, including non-independence between train and test. This justifies splitting by physical item or capture session rather than by image or crop.

---

## 5. Smartphone penetration (motivation: "most people already carry a camera")
- **ITU, *Facts and Figures 2025*** (17 Nov 2025) [50]:
  - About **6 billion people, roughly three-quarters of the world's population, use the Internet in 2025**, and 2.2 billion remain offline.
  - 5G covers 55% of the world's population.
  - Search snippets of the report say "over four in five people" aged 10+ own a mobile phone. This was not seen on the press-release page itself. **[UNVERIFIED]**
- **GSMA, *State of Mobile Internet Connectivity 2025*** (9 Sep 2025) [51]:
  - **4.7 billion people (58% of the world's population) use mobile internet on their own device**.
  - 96% live within mobile-broadband coverage, and 3.1 billion are covered but not using it.
  - An entry-level internet-enabled handset costs about 16% of average monthly income in LMICs.
- **India.**
  - TRAI's yearly indicators [52]: **1,330.58 million telephone subscribers** (1,282.33 million wireless) at end-March 2026; tele-density **93.26%**; **1,065.88 million broadband subscribers**.
  - Ericsson Mobility Report (Nov 2025) [53] [SECONDARY]: **394 million 5G subscriptions** in India at end-2025 (32% of mobile subscriptions). The India region has the world's highest data use per smartphone at about 36 GB per month.
  - A precise official count of *smartphone users* in India was not found. Use subscriptions and broadband figures instead. **[UNVERIFIED smartphone-user count]**

*Suggested sentence:* "With about 4.7 billion people using mobile internet on their own device worldwide [51], and over a billion broadband subscribers in India alone [52], a phone camera is the most widely available inspection instrument a consumer has."

---

## References (IEEE style)

[1] OECD/EUIPO, *Mapping Global Trade in Fakes 2025: Global Trends and Enforcement Challenges* (Illicit Trade series). Paris, France: OECD Publishing, 2025, doi: 10.1787/94d3b29f-en. [Online]. Available: https://www.oecd.org/en/publications/mapping-global-trade-in-fakes-2025_94d3b29f-en.html [Accessed: 27-Nov-2026].

[2] "Tacit acceptance of fakes by consumers – EUIPO study," *Law Society Gazette (Ireland)*, Jun. 2023. [Online]. Available: https://www.lawsociety.ie/gazette/top-stories/2023/june/tacit-acceptance-of-fakes-by-consumers--euipo-study/ [Accessed: 27-Nov-2026]. (Reporting EUIPO, *European Citizens and Intellectual Property: Perception, Awareness and Behaviour – 2023*, 12 Jun. 2023.)

[3] "83% of Europeans believe buying counterfeits supports bad behavior; 65% say it can be acceptable," *IP CloseUp*, 11 Jul. 2023. [Online]. Available: https://ipcloseup.com/2023/07/11/83-of-europeans-believe-buying-counterfeits-supports-bad-behavior-65-say-it-can-be-acceptable/ [Accessed: 27-Nov-2026].

[4] "Half of young people find it acceptable to buy fakes," *RTÉ News*, 12 Jun. 2023. [Online]. Available: https://www.rte.ie/news/business/2023/0612/1388371-half-of-young-people-find-it-acceptable-to-buy-fakes [Accessed: 27-Nov-2026].

[5] Marks & Clerk, "EUIPO reports on the significant economic effects of counterfeiting in the clothing, cosmetics and toy sectors," 23 Jan. 2024. [Online]. Available: https://www.marks-clerk.com/insights/latest-insights/102ixv1-euipo-reports-on-the-significant-economic-effects-of-counterfeiting-in-the-clothing-cosmetics-and-toy-sectors [Accessed: 27-Nov-2026].

[6] World Health Organization, "1 in 10 medical products in developing countries is substandard or falsified," news release, 28 Nov. 2017. [Online]. Available: https://www.who.int/news/item/28-11-2017-1-in-10-medical-products-in-developinG-countries-is-substandard-or-falsified [Accessed: 27-Nov-2026].

[7] "25-30% of the market in India is counterfeit: ASPA-CRISIL report," *PrintWeek India*, 25 Jan. 2023. [Online]. Available: https://www.printweek.in/news/25-30-of-the-market-in-india-is-counterfeit-aspa-crisil-report--57137 [Accessed: 27-Nov-2026].

[8] "35% of Indians encountered fake products in the last one year alone: ASPA–CRISIL State of Counterfeiting in India 2025 report," *IT Voice*, 16 Mar. 2026. [Online]. Available: https://www.itvoice.in/35-of-indians-encountered-fake-products-in-the-last-one-year-alone-aspa-crisil-state-of-counterfeiting-in-india-2025-report-reveals-alarming-trends [Accessed: 27-Nov-2026].

[9] ANI, "Textiles, FMCG products account for about 90% of illicit trade into India, finds FICCI CASCADE study," *ThePrint*, 25 Sep. 2024. [Online]. Available: https://theprint.in/economy/textiles-fmcg-products-account-for-about-90-of-illicit-trade-into-india-finds-ficci-cascade-study/2283264 [Accessed: 27-Nov-2026].

[10] A. Sharma, V. Srinivasan, V. Kanchan, and L. Subramanian, "The fake vs real goods problem: Microscopy and machine learning to the rescue," in *Proc. 23rd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '17)*, Halifax, NS, Canada, 2017, pp. 2011–2019, doi: 10.1145/3097983.3098186.

[11] J. Happich, "Product authentication as a service runs AI algorithm on close-up images," *eeNews Europe*, 28 Jul. 2017. [Online]. Available: https://www.eenewseurope.com/en/product-authentication-as-a-service-runs-ai-algorithm-on-close-up-images/ [Accessed: 27-Nov-2026].

[12] T. W. Cowen, "Spot fakes using this handy A.I. device," *Complex*, 5 Sep. 2017. [Online]. Available: https://www.complex.com/life/2017/09/spot-fakes-using-a-i-device-entrupy [Accessed: 27-Nov-2026].

[13] A. Sharma, L. Subramanian, and V. Srinivasan, "Authenticating physical objects using machine learning from microscopic variations," European Patent EP3129896B1, Entrupy Inc., granted 14 Feb. 2024 (priority 9 Apr. 2014). [Online]. Available: https://patents.google.com/patent/EP3129896B1/en [Accessed: 27-Nov-2026].

[14] A. Sharma *et al.*, "Shoe authentication device and authentication process," U.S. Patent 11 151 583 B2, Entrupy Inc., 19 Oct. 2021 (priority 21 Oct. 2019). [Online]. Available: https://patents.google.com/patent/US11151583B2/en [Accessed: 27-Nov-2026].

[15] H. Sangappa, A. Jaiswal, A. Yadav, P. Likhar, and A. Sharma, "Macroscopic fingerprinting," European Patent Application EP4449351A1, Entrupy Inc., published 23 Oct. 2024 (priority 15 Dec. 2021). [Online]. Available: https://patents.google.com/patent/EP4449351A1/en [Accessed: 27-Nov-2026].

[16] Entrupy Inc., "Luxury authentication." [Online]. Available: https://www.entrupy.com/luxury-authentication/ [Accessed: 27-Nov-2026].

[17] Entrupy Inc., "Pricing." [Online]. Available: https://www.entrupy.com/pricing/ [Accessed: 27-Nov-2026].

[18] EUIPO, "Two-dimensional barcodes," in *Anti-Counterfeiting and Anti-Piracy Technology Guide*. [Online]. Available: https://euipo.europa.eu/anti-counterfeiting-and-anti-piracy-technology-guide/print/pdf/node/23 [Accessed: 27-Nov-2026].

[19] EUIPO, "Tags," in *Anti-Counterfeiting and Anti-Piracy Technology Guide*. [Online]. Available: https://euipo.europa.eu/anti-counterfeiting-and-anti-piracy-technology-guide/print/pdf/node/39 [Accessed: 27-Nov-2026].

[20] EUIPO, "Traditional holograms," in *Anti-Counterfeiting and Anti-Piracy Technology Guide*. [Online]. Available: https://euipo.europa.eu/anti-counterfeiting-and-anti-piracy-technology-guide/print/pdf/node/20 [Accessed: 27-Nov-2026].

[21] A. Juels, "RFID security and privacy: A research survey," *IEEE J. Sel. Areas Commun.*, vol. 24, no. 2, pp. 381–394, Feb. 2006, doi: 10.1109/JSAC.2005.861395.

[22] FASHIONPHILE, "FASHIONPHILE Certified." [Online]. Available: https://www.fashionphile.com/fashionphile-certified [Accessed: 27-Nov-2026].

[23] A. Sharma, L. Subramanian, and E. A. Brewer, "PaperSpeckle: Microscopic fingerprinting of paper," in *Proc. 18th ACM Conf. Computer and Communications Security (CCS)*, 2011, pp. 99–110.

[24] J. D. R. Buchanan *et al.*, "'Fingerprinting' documents and packaging," *Nature*, vol. 436, p. 475, 2005, doi: 10.1038/436475a.

[25] C.-W. Wong and M. Wu, "Counterfeit detection based on unclonable feature of paper using mobile camera," *IEEE Trans. Inf. Forensics Security*, vol. 12, no. 8, pp. 1885–1899, 2017, doi: 10.1109/TIFS.2017.2694404.

[26] NC State Engineering, "New authentication system uses unclonable, microscopic features to detect counterfeits with smartphone," 20 May 2022. [Online]. Available: https://engr.ncsu.edu/news/2022/05/20/new-authentication-system-uses-unclonable-microscopic-features-to-detect-counterfeits-with-smartphone/ [Accessed: 27-Nov-2026].

[27] T. D. Pham, C. Park, D. T. Nguyen, G. Batchuluun, and K. R. Park, "Deep learning-based fake-banknote detection for the visually impaired people using visible-light images captured by smartphone cameras," *IEEE Access*, vol. 8, pp. 63144–63161, 2020, doi: 10.1109/ACCESS.2020.2984019.

[28] J. Peng, B. Zou, and C. Zhu, "A two-stage deep learning framework for counterfeit luxury handbag detection in logo images," *Signal, Image Video Process.*, vol. 17, no. 4, pp. 1439–1448, 2023, doi: 10.1007/s11760-022-02352-7.

[29] A. Şerban, G. Ilaş, and G.-C. Poruşniuc, "SpotTheFake: An initial report on a new CNN-enhanced platform for counterfeit goods detection," arXiv:2002.06735, 2020.

[30] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, 2002, doi: 10.1109/TPAMI.2002.1017623.

[31] R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973, doi: 10.1109/TSMC.1973.4309314.

[32] A. K. Jain and F. Farrokhnia, "Unsupervised texture segmentation using Gabor filters," *Pattern Recognit.*, vol. 24, no. 12, pp. 1167–1186, 1991, doi: 10.1016/0031-3203(91)90143-S.

[33] M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed, and A. Vedaldi, "Describing textures in the wild," in *Proc. IEEE CVPR*, 2014, pp. 3606–3613, doi: 10.1109/CVPR.2014.461.

[34] M. Cimpoi, S. Maji, and A. Vedaldi, "Deep filter banks for texture recognition and segmentation," in *Proc. IEEE CVPR*, 2015, pp. 3828–3836, doi: 10.1109/CVPR.2015.7299007.

[35] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature pyramid networks for object detection," in *Proc. IEEE CVPR*, 2017, pp. 2117–2125.

[36] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.

[37] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, "Densely connected convolutional networks," in *Proc. IEEE CVPR*, 2017, pp. 4700–4708.

[38] A. Howard *et al.*, "Searching for MobileNetV3," in *Proc. IEEE/CVF ICCV*, 2019, pp. 1314–1324.

[39] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th ICML*, PMLR vol. 97, 2019, pp. 6105–6114.

[40] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF CVPR*, 2022, pp. 11976–11986.

[41] A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.

[42] H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jégou, "Training data-efficient image transformers & distillation through attention," in *Proc. 38th ICML*, PMLR vol. 139, 2021, pp. 10347–10357.

[43] Z. Liu *et al.*, "Swin Transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF ICCV*, 2021, pp. 10012–10022.

[44] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Trans. Mach. Learn. Res.*, 2024; arXiv:2304.07193.

[45] A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. 38th ICML*, PMLR vol. 139, 2021, pp. 8748–8763.

[46] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.

[47] R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut learning in deep neural networks," *Nat. Mach. Intell.*, vol. 2, no. 11, pp. 665–673, 2020, doi: 10.1038/s42256-020-00257-z.

[48] A. Torralba and A. A. Efros, "Unbiased look at dataset bias," in *Proc. IEEE CVPR*, 2011, pp. 1521–1528, doi: 10.1109/CVPR.2011.5995347.

[49] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.

[50] International Telecommunication Union, "Connecting the world and beyond" (Facts and Figures 2025 press release), Geneva, 17 Nov. 2025. [Online]. Available: https://www.itu.int/en/mediacentre/Pages/PR-2025-11-17-Facts-and-Figures.aspx [Accessed: 27-Nov-2026].

[51] GSMA, "GSMA calls for renewed focus on closing the usage gap as more than 3 billion people remain offline despite available mobile internet services," press release, London, 9 Sep. 2025. [Online]. Available: https://www.gsma.com/newsroom/press-release/gsma-calls-for-renewed-focus-on-closing-the-usage-gap-as-more-than-3-billion-people-remain-offline-despite-available-mobile-internet-services/ [Accessed: 27-Nov-2026].

[52] Telecom Regulatory Authority of India, "The Indian Telecom Services Yearly Performance Indicators for the year 2025-26," Press Release No. 127/2026, New Delhi, 5 Oct. 2026. [Online]. Available: https://trai.gov.in/sites/default/files/2026-10/PR_No127of2026.pdf [Accessed: 27-Nov-2026].

[53] "Robust demand for FWA in India: Ericsson Mobility Report, November 2025," *TelecomTalk*, 21 Nov. 2025. [Online]. Available: https://telecomtalk.info/robust-demand-for-fwa-in-india-ericsson/1001817 [Accessed: 27-Nov-2026].
