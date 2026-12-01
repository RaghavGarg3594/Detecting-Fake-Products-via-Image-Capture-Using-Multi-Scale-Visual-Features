"""Generate the final LaTeX report (layout of the department's sample report), compile it to PDF and convert to DOCX.

  python docs/report_source/build_final.py
Numbers for Phases 3-5 are read from results/report_numbers/*.json (computed from the saved result files by
make_assets.py and make_assets_ext.py); figures are read from docs/figures.
Phase 1 and Phase 2 numbers are the team's recorded results for those phases.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE.parent / "figures"                              # figures used in the report
NUM = HERE.parents[1] / "results" / "report_numbers"       # numbers used in the report
OUT = HERE.parent  # report/
NAME = "FakeProductDetection_Sumit_Panel3"
DATE = "28/11/2026"

pc = json.load(open(NUM / "final_per_class.json"))
tb = json.load(open(NUM / "tables.json"))
vw = json.load(open(NUM / "views.json"))


def p(x):
    return f"{100 * x:.1f}\\%"


def q(x):
    return f"{x:.1f}\\%"


a, j = pc["adidas"], pc["jockey"]
PRETTY = {"convnext_t": "ConvNeXt-Tiny", "deit_s": "DeiT-Small", "vit_s16": "ViT-Small/16", "swin_t": "Swin-Tiny",
          "resnet50": "ResNet-50", "effnet_b0": "EfficientNet-B0", "mobilenetv3": "MobileNetV3-Large",
          "dinov2_s": "DINOv2-Small (fine-tuned)"}
ft_rows = []
for arch in ["resnet50", "effnet_b0", "mobilenetv3", "convnext_t", "swin_t", "deit_s", "vit_s16", "dinov2_s"]:
    ra = tb["adidas_ft"].get(arch)
    rj = tb["jockey_ft"].get(arch)
    params = (ra or rj)["params"]
    ft_rows.append(f"{PRETTY[arch]} & {params:.1f} & {q(ra['val']) if ra else '--'} & {q(rj['val']) if rj else '--'} \\\\")
FT_ROWS = "\n".join(ft_rows)

TEX = r"""\documentclass[11pt,a4paper]{report}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{array}
\usepackage{setspace}
\usepackage[labelsep=colon,font=normalsize]{caption}
\usepackage{float}
\usepackage{enumitem}
\usepackage[hidelinks=false,colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue]{hyperref}
\onehalfspacing
\setlength{\parskip}{0pt}
\graphicspath{{assets/}}
\begin{document}

%-------------------------------------------------------------------- title page
\begin{titlepage}
\begin{center}
\vspace*{1.2cm}
{\LARGE Detecting Fake Products via Image Capture Using\\[2pt] Multi-Scale Visual Features\par}
\vspace{1cm}
{\small Minor Project Report Submitted in Partial Fulfilment of the Requirements for the Degree of\par}
\vspace{1.4cm}
{\large\bfseries Bachelor of Technology\par}
\vspace{0.2cm}
{\small\itshape in\par}
\vspace{0.2cm}
{\large\bfseries Computer Science and Engineering\par}
\vspace{1.3cm}
{\itshape Submitted by\par}
\vspace{0.5cm}
Raghav Garg (Roll No. 2310110697)\\
Shashwat Rajan (Roll No. 2510111019)\par
\vspace{0.9cm}
{\large\bfseries\itshape Under the Supervision of\par}
\vspace{0.3cm}
{\bfseries Sumit Shekhar\\ Department of Computer Science and Engineering\par}
\vspace{1.3cm}
\includegraphics[width=0.42\textwidth]{snu_logo.jpeg}\par
\vspace{1.3cm}
{\small\bfseries Shiv Nadar University, Delhi NCR\par}
\vspace{0.3cm}
{\small\bfseries Department of Computer Science and Engineering\par}
\vspace{0.3cm}
{\small Panel 3\par}
\end{center}
\end{titlepage}

\pagenumbering{roman}
\setcounter{page}{2}

%-------------------------------------------------------------------- declaration
\chapter*{Declaration}
I/We declare that this written submission represents my ideas in my own words and where others' ideas or words have
been included, I have adequately cited and referenced the original sources. I also declare that I have adhered to all
principles of academic honesty and integrity and have not misrepresented or fabricated or falsified any
idea/data/fact/source in my submission. I understand that any violation of the above will be cause for disciplinary
action by the University and can also evoke penal action from the sources which have thus not been properly cited or
from whom proper permission has not been taken when needed.

\vspace{1.5cm}
\noindent Name of the Student: RAGHAV GARG (2310110697)\\[\baselineskip]
Signature: \rule{6cm}{0.4pt}\qquad Date: <<DATE>>

\vspace{1.5cm}
\noindent Name of the Student: SHASHWAT RAJAN (2510111019)\\[\baselineskip]
Signature: \rule{6cm}{0.4pt}\qquad Date: <<DATE>>
\clearpage

%-------------------------------------------------------------------- acknowledgement
\chapter*{Acknowledgement}
We would like to express our deepest gratitude to Sumit Shekhar for his continuous support, expert guidance and
encouragement throughout this project. His insightful feedback, especially on how to evaluate our models fairly, has been
instrumental in shaping the direction of this work.

We are also thankful to the Department of Computer Science and Engineering at Shiv Nadar University for providing the
necessary resources and an encouraging environment to carry out this project.

A special thanks to our families and friends for their endless support, patience and understanding, which has been a
source of strength throughout.

\vspace{0.8cm}
\noindent Regards,\\
Raghav Garg\\
Shashwat Rajan
\clearpage

\hypersetup{linkcolor=black}
\tableofcontents
\clearpage
\phantomsection
\addcontentsline{toc}{chapter}{List of Tables}
\listoftables
\clearpage
\phantomsection
\addcontentsline{toc}{chapter}{List of Figures}
\listoffigures
\clearpage
\chapter*{List of Abbreviations}
\addcontentsline{toc}{chapter}{List of Abbreviations}
\begin{tabular}{@{}p{3cm}p{11cm}@{}}
<<ABBREV>>
\end{tabular}
\clearpage
\hypersetup{linkcolor=blue}

%-------------------------------------------------------------------- abstract
\chapter*{Abstract}
\addcontentsline{toc}{chapter}{Abstract}
Counterfeit goods are among the largest illicit trades in the world, and clothing and footwear are the categories most
often seized at borders. Most counterfeits now reach buyers directly through online orders, so the final check on
authenticity increasingly falls on the consumer. Existing protections such as holograms, serial numbers and QR codes
must be added at the time of manufacture and can themselves be copied, while expert and microscope-based authentication
services are costly and are not available to an ordinary buyer.

This project explores whether an ordinary smartphone camera can separate genuine products from counterfeits without any
additional hardware. Our approach is based on the observation that genuine and counterfeit goods differ in their
microstructure, such as the regularity of the knit, the shape of yarn loops and the quality of printing, and that these
differences appear differently at different magnifications. We first studied how microstructure changes as food items
deteriorate over time, and then carried the same idea over to counterfeit detection. Photographs of real and fake Adidas
and Jockey products were analysed at multiple zoom levels using multi-scale visual features, which combine the overall
layout of the product with progressively finer close-up views of its texture, extracted by modern self-supervised
vision models and passed to a simple classifier.

The study shows that microstructural differences between real and fake products can be captured from normal phone
photographs, that combining several scales of view is more informative than any single view, and that the highest zoom
level is the most reliable for products that carry no visible logo. These findings suggest that a low-cost, phone-based
first check for counterfeit goods is practical and can be strengthened further with larger and more varied photo
collections.

\clearpage
\pagenumbering{arabic}

%====================================================================== CHAPTER 1
\chapter{Introduction: Background and Motivation}
\section{The Counterfeit Problem}
Counterfeiting is one of the largest illicit trades in the world. The most recent joint study of the OECD and the
European Union Intellectual Property Office estimates that international trade in counterfeit goods was worth up to USD
467 billion in 2021, or 2.3\% of all world imports, and up to 4.7\% of imports into the European Union. Almost half of
the 96 product categories studied are affected, and the goods seized most often are everyday consumer items: in 2020--21,
clothing accounted for 21.6\% and footwear for 21.4\% of all customs seizures. The same study found that 79\% of seizures
were small parcels of fewer than ten items, which shows that fakes are increasingly shipped straight to individual
buyers.

The harm is not only economic. EUIPO estimates that counterfeit clothing costs legitimate producers in the EU about EUR 12
billion of sales every year. In India, a 2025 ASPA--CRISIL survey reported that about 35\% of urban consumers came across
counterfeit products in the previous year, and that apparel was one of the most affected categories, with 31\% of
respondents encountering or buying fake apparel. Counterfeits also raise safety concerns for products such as medicines
and automotive parts.

\section{Why Existing Checks Fall Short}
Brands protect their products with features such as holograms, printed serial numbers, QR codes and RFID or NFC tags.
These have two basic limitations. First, they have to be added during manufacture, so they say nothing about the huge
number of low-cost items, such as socks or innerwear, that carry no tag at all. Second, they can be copied: in 2020--21,
one in five customs seizures consisted of packaging, labels and authentication parts such as holograms and QR codes,
shipped separately to be attached to fakes near the market. Expert authentication services avoid these problems, but they
charge for every item and can take hours, which is far more than the price of the products we study.

\section{Motivation}
The smartphone camera is the one inspection tool that almost every buyer already carries. About 4.7 billion people used
mobile internet on their own device in 2025, and India alone had more than one billion broadband subscribers in 2026.
Modern phones also offer optical and digital zoom that, at close range, can resolve individual knit loops and print
edges. If the visual differences between genuine and counterfeit goods can be captured well enough by such a camera, then
a free and instant first check becomes possible for anyone, without the microscope attachment that commercial systems
rely on.

\section{Objective}
The objective of this project is to capture the microstructural differences between real and fake Adidas and Jockey
products at multiple different zoom levels from ordinary smartphone photographs, and to use these multi-scale visual
features to classify a product as real or fake.

%====================================================================== CHAPTER 2
\chapter{Literature Review}
\section{Conventional Anti-Counterfeiting Measures}
Overt features such as holograms, colour-shifting inks, serial numbers and QR codes are meant to be checked by eye or with
a phone, while covert features such as taggants and RFID chips need dedicated readers. All of them physically add a tag
to the product, and such a tag can be removed, forged, duplicated or moved to another product. EUIPO's technology guide
notes that QR codes on their own offer no protection against copies, and low-cost RFID tags have limited cryptographic
strength, so cloning remains a real threat. Manual authentication by trained experts is accurate but slow and paid per
item. None of these helps a buyer who is holding an untagged pair of socks bought online.

\section{Ennoventure: Invisible Signatures on Packaging}
Ennoventure is a brand-protection company that works on the same problem from the side of the manufacturer. It embeds an
invisible cryptographic signature into the artwork of a product's packaging or label, which any smartphone can then scan to
check whether the pack is genuine. The signature is added without new inks, materials or changes to the production line,
and the company reports that its technology is live in more than 160 countries, across sectors that include
pharmaceuticals, consumer goods, automotive parts and luxury goods and apparel. Ennoventure shows how far phone-based
verification has already reached in practice. Like other tag-based protection, however, it authenticates the signature
printed on the pack, which has to be added by the brand at manufacture; it does not look at the product itself.

\section{Entrupy: Microscopy-Based Authentication}
The closest prior work is Entrupy, a commercial authentication system built on the idea that goods made by the genuine
process share microscopic surface characteristics that counterfeit processes do not reproduce. Entrupy uses a low-cost
handheld microscope attached to a phone, with a field of view of about one square centimetre at 200--300x magnification.
On leather, fabric, plastic, paper, jerseys and pills, its authors compared a bag-of-visual-words method with
convolutional neural networks and reported per-image accuracies of 95--98.8\% for the neural networks. Three Entrupy
patents describe the main ideas: one authenticates objects from microscopic images using a vote between a neural network,
a support vector machine and an anomaly detector; a second authenticates shoes by measuring the geometry of
segmented regions captured in a multi-camera light box; and a third matches a new smartphone photograph against a stored
reference image of the same individual item. Commercially, Entrupy is offered as a monthly subscription.

The key difference from our work is the capture device. Entrupy depends on a microscope attachment, whereas we ask how far
the normal phone camera, which most people already own, can go. Table~\ref{tab:entrupy} summarises the comparison.

\begin{table}[H]
\centering
\caption{Comparison of Entrupy with the approach of this project}
\label{tab:entrupy}
\small
\begin{tabular}{@{}p{3.0cm}p{5.6cm}p{5.6cm}@{}}
\toprule
\textbf{Aspect} & \textbf{Entrupy} & \textbf{This project} \\
\midrule
Capture hardware & Dedicated handheld microscope attachment (100--300x) & Unmodified smartphone camera with built-in zoom \\
Cost to user & Monthly subscription (from about USD 139 per month) & None beyond the phone \\
Accessibility & Resellers, retailers and authentication services & Any phone owner \\
Visual signal & Microscopic surface texture of the material & Multi-scale: product layout, knit and print structure, fine texture \\
Reported accuracy & 95--98.8\% per image & <<ENTRUPY_OURS>> \\
Scalability & Requires the device for every check & Software only \\
\bottomrule
\end{tabular}
\end{table}

\section{Counterfeit Detection with Ordinary Cameras}
Several studies show that ordinary cameras can capture useful authenticity cues. The idea that natural surface
microstructure identifies an object goes back to laser-speckle fingerprinting of paper and packaging, and PaperSpeckle
later showed that the microscopic fibre pattern of paper can serve as a unique, unclonable fingerprint. Wong and Wu then
showed that a consumer mobile camera, without a microscope, can capture the micro-texture of paper well enough to detect
counterfeit documents. This is the result that comes closest to our own setting, because it relies only on the optics of
an ordinary phone.

Deep learning on smartphone photographs has also been applied to other kinds of counterfeits. Pham and colleagues trained a
convolutional network to detect fake banknotes from visible-light photographs taken with smartphone cameras, with the aim
of helping visually impaired users. Peng and colleagues proposed a two-stage deep learning framework for counterfeit luxury
handbags that works on photographs of the logo region, and the SpotTheFake platform used transfer learning on product
photographs for counterfeit detection. Most of these systems either authenticate one specific item, rely on large printed
marks such as logos. It is therefore still unclear how much information about material quality survives at different
phone zoom levels.

\section{Texture Description}
Fabric authenticity is largely a texture problem. Classical texture descriptors include local binary patterns, which
encode the sign of intensity differences around each pixel, grey-level co-occurrence statistics, which summarise how often
pairs of grey levels occur at a given distance and direction, and Gabor filter banks, which measure the response of the
image to oriented band-pass filters. These descriptors are fast and interpretable, and we used grey-level co-occurrence
features in the first phase of this project. Later work showed that features from pretrained deep networks, pooled over
the image without regard to position, describe textures better than these handcrafted descriptors, even for texture
categories that the network has never been trained on.

\section{Deep and Self-Supervised Visual Features}
Convolutional networks such as ResNet, EfficientNet, MobileNetV3 and ConvNeXt are the standard image classifiers.
ResNet introduced residual connections that make very deep networks trainable; EfficientNet scales depth, width and input
resolution together; MobileNetV3 is designed for fast inference on phones; and ConvNeXt modernises the convolutional design
with large kernels and layer normalisation. Vision transformers (ViT) split an image into patches of 16$\times$16 pixels and
process them with self-attention. DeiT showed that such transformers can be trained efficiently on ImageNet alone, and
Swin Transformer introduced shifted local windows that make attention cheaper for high-resolution images.

All of these networks are normally trained with labels. Self-supervised learning instead trains a network on unlabelled
images, for example by asking it to produce consistent descriptions of different views of the same image. CLIP learns
image features from images paired with text captions. DINOv2 trains vision transformers by self-distillation on a curated
collection of 142 million images, and is released in several sizes (Small, Base, Large and Giant). Its features work well
with a simple linear classifier, without changing the network itself, which is attractive when only a few hundred images
per class are available, as in our Adidas data.

\section{Multi-Scale Representations}
Feature pyramid networks combine coarse, semantically strong features with fine, spatially precise ones. Our setting adds
a second kind of scale: the same product is photographed at several zoom levels, and each photograph can be analysed as a
whole view and as smaller close-up crops. The whole view shows the layout of the product and any logo, while the close-up
crops show individual knit loops and yarn texture. Combining both kinds of view is the central idea of this project.

\section{Shortcut Learning and Fair Evaluation}
Deep networks are known to pick up any cue that separates the classes in the training data, including cues that have
nothing to do with the task, such as the background, the lighting or the camera. This behaviour is called shortcut
learning. Torralba and Efros showed that image datasets carry signatures of the way they were collected, so accuracy
measured within one dataset often overstates how well a model works elsewhere. Kapoor and Narayanan list several forms of
leakage between training and test data, including near-identical samples appearing in both. For our task this means that
photographs taken in the same burst should never be split between training and test data.

\section{Visual Explanation of Network Decisions}
Gradient-weighted class activation mapping (Grad-CAM) highlights the regions of an image that most influence a network's
decision, by weighting the feature maps of a late layer with the gradients of the predicted class. We use it to check
whether our networks look at the fabric itself, at the logo, or at the background.

\section{Comparison of Related Approaches}
Table~\ref{tab:related} summarises the approaches discussed in this chapter and how they relate to this project.

\begin{table}[!htbp]
\centering
\caption{Summary of related approaches to authentication and counterfeit detection}
\label{tab:related}
\small
\begin{tabular}{@{}p{3.4cm}p{3.0cm}p{3.6cm}p{4.2cm}@{}}
\toprule
\textbf{Approach} & \textbf{Imaging} & \textbf{Signal used} & \textbf{Limitation for our setting} \\
\midrule
Holograms, QR codes, RFID & Eye, phone or reader & Added tag & Must be added at manufacture; tags can be copied \\
Expert authentication & Human inspection & Workmanship & Paid per item; slow \\
Entrupy & Phone with microscope & Microscopic surface texture & Needs the attachment and a subscription \\
Ennoventure & Phone camera & Invisible signature printed on the packaging & Must be added by the brand at manufacture \\
Paper fingerprinting & Laser, microscope or phone & Fibre pattern of paper & Identifies one item; needs a stored reference \\
Smartphone banknote and handbag detectors & Phone camera & Printed patterns and logos & Depends on large printed marks \\
This project & Unmodified phone camera at several zoom levels & Layout, knit and print structure, fine texture & Accuracy depends on zoom level and on the phone \\
\bottomrule
\end{tabular}
\end{table}

\section{Summary of the Research Gap}
Commercial systems show that micro-texture can authenticate goods but require microscope hardware, signature-based systems
such as Ennoventure need a mark added by the brand, and published smartphone systems mostly rely on logos or on reference
images of individual items. None of them reads the product's own microstructure with nothing more than a phone camera. There is little evidence on whether
low-cost garments can be classified as real or fake from ordinary phone photographs, and on which zoom level carries the
useful information. This project addresses both questions.

%====================================================================== CHAPTER 3
\chapter{System Architecture}
\section{Overview}
Our system takes a smartphone photograph of a product, looks at it at several scales, from the whole product down to small
close-up patches, describes each view with a pretrained vision model, and combines these descriptions in a classifier that
decides whether the product is real or fake. The same pipeline is used for both products in this study, and the final
model is offered to the user through a local web application.

Figure~\ref{fig:arch} shows the two parts of the system. In the offline part, photographs of real and fake products are
captured, prepared, cut into multi-scale views and described by frozen DINOv2 encoders; a linear classifier is then
trained on these descriptions and saved together with the statistics needed for standardisation. In the online part, the
local web application receives new photographs from the user, applies exactly the same pre-processing and multi-scale
views, and uses the saved model to return a verdict and the probability that the product is fake. Because the two parts
share the same code for pre-processing and feature extraction, a photograph is treated in the same way during training
and during use.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{architecture.png}
\caption{System architecture: offline model building and online use in the local web application}
\label{fig:arch}
\end{figure}

\section{Data Captured}
We photographed real and counterfeit socks of two brands. Adidas socks carry a knitted or printed logo, and the
counterfeit logo differs visibly in letter shape and placement. Jockey socks have no visible logo in the photographed
regions, so real and fake differ only in knit structure, yarn texture and finishing, which makes them the harder product.
Adidas was photographed at 2x, 5x and 10x zoom (1,437 images) and Jockey at 3x, 6x and 10x zoom (4,113 images), giving
5,550 photographs in total. Figures~\ref{fig:adidas} and \ref{fig:jockey} show typical real and fake photographs at every zoom
level.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.40\textwidth]{samples_adidas.png}
\caption{Real (blue frame) and fake (orange frame) Adidas socks at 2x and 5x zoom}
\label{fig:adidas}
\vspace{0.4cm}
\includegraphics[width=0.60\textwidth]{samples_jockey.png}
\caption{Real (blue frame) and fake (orange frame) Jockey socks at 3x, 6x and 10x zoom}
\label{fig:jockey}
\end{figure}

\section{Hardware and Software Environment}
The photographs were taken with two smartphones, a CMF by Nothing Phone 1 and a Samsung Galaxy S23. All processing and
training was carried out on a laptop with the following configuration:
\begin{itemize}[noitemsep]
\item \textbf{Hardware:} NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), 20-thread CPU, 25.5 GB RAM, Windows 11.
\item \textbf{Software:} Python 3.13, PyTorch 2.6 with CUDA 12.4, the timm model library for pretrained networks,
scikit-learn and XGBoost for classical models, OpenCV and Pillow for image processing, Matplotlib for plots, and
Streamlit for the local web application.
\end{itemize}

\section{Source Code}
The complete source code of all five phases, the configuration files, the result tables, the local web application and
this report are available in the project repository:

\begin{center}
\small\url{https://github.com/RaghavGarg3594/Detecting-Fake-Products-via-Image-Capture-Using-Multi-Scale-Visual-Features}
\end{center}

%====================================================================== CHAPTER 4
\chapter{Methodology}
We carried out the project in five phases. In the first phase we checked whether microstructural changes can be learnt at
all, using cookies and biscuits that deteriorate over a week. In the second phase we tested the same idea under different
capture conditions and zoom levels. Having seen that deterioration-related microstructural differences can be picked up
from phone photographs, we applied the same understanding to counterfeit detection: real and fake products also differ
in their microstructure, so in Phases 3 and 4 we classified real and fake Adidas and Jockey products. In Phase 5 we built a
local web application around the final model.

\section{Phase 1: Microstructural Change in Cookies and Biscuits over Seven Days}
The first phase asked a simple question: can a phone camera see microstructural change at all? Food items are a
convenient test case because their surface changes slowly and predictably as they absorb moisture and go stale, so the
correct label is known from the day on which the photograph was taken.

\subsection{Data Collection and Labelling}
A cookie and a biscuit were photographed twice a day, at 10 am and 10 pm, for seven consecutive days, using a smartphone
with a clip-on 10x macro lens under fixed lighting from two LED lights and a table lamp. After removing blurred and
duplicate photographs, 3,119 images remained. Days 1--2 were labelled \emph{new}, days 3--4 \emph{mid} and days 5--7
\emph{old}, so the task was to tell the age of the item from its surface microstructure alone (Table~\ref{tab:p1labels}).
The images were divided into training, validation and test sets stratified by day; 466 images were used for validation
and 309 were held out for the final test.

\begin{table}[!htbp]
\centering
\caption{Phase 1: age classes and the number of held-out test images in each class}
\label{tab:p1labels}
\begin{tabular}{@{}llc@{}}
\toprule
\textbf{Class} & \textbf{Days} & \textbf{Test images} \\
\midrule
New & Days 1--2 & 65 \\
Mid & Days 3--4 & 62 \\
Old & Days 5--7 & 182 \\
\midrule
Total & & 309 \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Models}
We trained a ResNet-50 baseline and three stronger networks: ConvNeXt-Tiny at 224$\times$224 pixels, ConvNeXt-Tiny at
384$\times$384 pixels, and EfficientNet-B3 at 300$\times$300 pixels (Table~\ref{tab:p1models}). All networks start from
ImageNet weights. We also built a weighted ensemble of the three stronger networks, a classifier on grey-level
co-occurrence (GLCM) texture features alone, and a model based on DINOv2, the self-supervised vision transformer that
describes each photograph without being trained on our labels. Finally, test-time augmentation (TTA) averages the
predictions of the best network over five transformed copies of each test image.

\begin{table}[!htbp]
\centering
\caption{Phase 1: networks, input size and training length}
\label{tab:p1models}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Network} & \textbf{Input} & \textbf{Batch} & \textbf{Max. ep.} & \textbf{Best ep.} & \textbf{Test acc.} \\
\midrule
<<P1_MODEL_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Training Settings}
The networks were trained with the settings in Table~\ref{tab:p1hyper}. For the first epochs only the new classification
layer is trained while the pretrained backbone stays frozen, after which the whole network is fine-tuned. Label smoothing,
Mixup and CutMix make the network less confident on ambiguous images, which matters here because the boundary between two
neighbouring days is not sharp. Training stops when the validation accuracy has not improved for several epochs, and the
weights of the best epoch are kept.

\begin{table}[!htbp]
\centering
\caption{Phase 1: training settings of the ConvNeXt-Tiny network}
\label{tab:p1hyper}
\begin{tabular}{@{}lc@{}}
\toprule
\textbf{Setting} & \textbf{Value} \\
\midrule
<<P1_HYPER_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Texture Features}
A grey-level co-occurrence matrix counts how often a pixel with grey level $i$ has a neighbour with grey level $j$ at
distance $d$ in direction $\theta$. After normalisation to probabilities $P(i,j)$, texture statistics such as
\begin{equation}
\text{contrast} = \sum_{i,j} (i-j)^2 P(i,j), \qquad
\text{energy} = \sum_{i,j} P(i,j)^2, \qquad
\text{homogeneity} = \sum_{i,j} \frac{P(i,j)}{1+|i-j|}
\end{equation}
describe how rough, uniform or smooth the surface is. We computed such statistics for several distances and directions,
giving a 96-dimensional texture vector per image. This vector was classified on its own with a random forest, a support
vector machine and XGBoost.

\subsection{Self-Supervised DINOv2 Features}
DINOv2 is a vision transformer trained by self-distillation on 142 million unlabelled images. Its image features describe
texture and local structure well without any training on our data, so a classifier on top of them needs only a few hundred
labelled images. In Phase 1 it reached 93.20\% on the held-out test images, second only to ConvNeXt-Tiny with test-time
augmentation, and it is the model that we later carried over to the real-versus-fake problem.

\section{Phase 2: The Same Idea under Different Capture Conditions}
Phase 1 used carefully controlled photographs. In practice a user will photograph a product in whatever light and
position is available, so the second phase is a stress test: we checked how the Phase 1 models behave when the
photographs are taken under harsh or poor lighting and other uncontrolled conditions, and then used exposure correction to
recover the lost accuracy. ConvNeXt is the base model of this phase.

\subsection{Capture Conditions}
New biscuit photographs were captured at 4x and 8x zoom under the twelve conditions listed in Table~\ref{tab:p2cond}, with
40--50 photographs for each condition, giving about 480--600 photographs per zoom level. A separate 10x sequence taken
under controlled conditions served as a reference.

\begin{table}[!htbp]
\centering
\caption{Phase 2: the twelve capture conditions, grouped by category}
\label{tab:p2cond}
\begin{tabular}{@{}lp{9cm}@{}}
\toprule
\textbf{Category} & \textbf{Conditions} \\
\midrule
Lighting & Low light; high light \\
Blur & No blur; slight blur; high blur \\
Environment & Indoors at home; outdoors in sunlight \\
Surface orientation & Flat surface; tilted surface \\
Composition & One biscuit; half biscuit; two biscuits \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Models Compared}
Three models from Phase 1 were compared (Table~\ref{tab:p2models}). Model 1 is the ConvNeXt-Tiny network, the base model
of this phase, Model 2 is DINOv2, and Model 3 is EfficientNet-B3, which adds squeeze-and-excitation attention to its
convolutional blocks.

\begin{table}[!htbp]
\centering
\caption{Phase 2: models compared under different capture conditions}
\label{tab:p2models}
\small
\begin{tabular}{@{}p{1.6cm}p{3.4cm}p{8.6cm}@{}}
\toprule
\textbf{Model} & \textbf{Architecture} & \textbf{Main feature} \\
\midrule
Model 1 & ConvNeXt-Tiny (base model) & 7$\times$7 depth-wise convolutions and layer normalisation; 224$\times$224 px input \\
Model 2 & DINOv2 & Self-supervised vision transformer features \\
Model 3 & EfficientNet-B3 & Compound scaling and squeeze-and-excitation attention; 300$\times$300 px input \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Exposure Correction}
The stress test showed that lighting is one of the main sources of error, so we tested two published methods for removing
lighting effects. The first is CoTF exposure correction (CVPR 2024), a real-time network that brightens under-exposed regions
and tones down over-exposed ones while keeping local edges. The second is intrinsic albedo extraction (TOG 2024), which
models an image as the product of a flat surface colour (albedo) and a shading layer, and keeps only the albedo. Each method was applied in two
ways: only to the test images, with the original model, and to all images, with the model retrained end-to-end on the
corrected images.

\section{Phase 3: Real versus Fake Adidas}
\subsection{Data Collection}
The two team members photographed the socks with their own smartphones (Section 3.3), using the phone's built-in zoom at
2x, 5x and 10x. The photographs were taken indoors under the same lighting set-up as in Phase 1, with the phone held by hand.
In some photographs the sock lies on a beige cloth that is visible at low zoom, while in others the fabric fills the whole
frame. Every image was checked for exact and near-exact duplicates, rotated to a common orientation and resized to 2048
pixels on its longer side. Table~\ref{tab:data} and Figure~\ref{fig:counts} give the number of distinct photographs for
every product, zoom level and class, for both phases of the real-versus-fake study. The two classes are close to balanced
at every zoom level.

\begin{table}[!htbp]
\centering
\caption{Number of distinct photographs per product, zoom level and class (both phones combined)}
\label{tab:data}
\begin{tabular}{@{}llrrr@{}}
\toprule
\textbf{Product} & \textbf{Zoom} & \textbf{Real} & \textbf{Fake} & \textbf{Total} \\
\midrule
<<DATASET_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.7\textwidth]{dataset_counts.png}
\caption{Number of real and fake photographs at each zoom level}
\label{fig:counts}
\end{figure}

\subsection{Multi-Scale Feature Pipeline}
Figure~\ref{fig:pipeline} shows the pipeline. Each photograph is converted to normalised grayscale, so that colour casts
from different lights and phones do not matter, and is then cut into 23 views at four scales: one central square that
shows the overall layout, six mid-size crops, eight fine crops and eight micro crops that show the knit and yarn texture.
Every view is passed through two frozen DINOv2 vision transformers (Base and Large). For each scale the features of its
crops are averaged, and the global and local features are joined into one multi-scale description of the photograph.
Before classification, the features are standardised separately for each camera and zoom level, which removes
differences caused by the phone and the lighting rather than by the product. A linear classifier then gives the
probability that the product is fake, and the predictions of the two encoders are averaged.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.52\textwidth]{pipeline_vertical.png}
\caption{Multi-scale real-versus-fake detection pipeline}
\label{fig:pipeline}
\end{figure}

\subsection{Pre-processing}
Each photograph is first rotated according to its orientation tag and resized so that its longer side is 2048 pixels. To
remove colour casts caused by the light source and by the phone's colour processing, we apply a grey-world white balance:
each colour channel $c$ is scaled so that its mean equals the mean of the three channels,
\begin{equation}
I'_c(x,y) = I_c(x,y)\,\frac{\bar{I}}{\bar{I}_c}, \qquad \bar{I} = \tfrac{1}{3}\left(\bar{I}_R + \bar{I}_G + \bar{I}_B\right).
\end{equation}
The luminance $Y$ is then standardised to a fixed mean and spread,
\begin{equation}
Y'(x,y) = 128 + 48\,\frac{Y(x,y) - \mu_Y}{\sigma_Y},
\end{equation}
so that over- and under-exposed photographs look alike. Finally the image is converted to grayscale and copied into three
channels, because the encoders expect colour input. Figure~\ref{fig:pre} shows the effect on one photograph.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.95\textwidth]{preprocess.png}
\caption{Pre-processing of a real Adidas photograph at 5x zoom}
\label{fig:pre}
\end{figure}

\subsection{Multi-Scale Views}
From each pre-processed photograph we cut square crops at four scales (Table~\ref{tab:scales}). The side of each crop is a
fixed fraction of the shorter side of the photograph, and the crops of each scale are placed on a regular grid that covers
the image. Every crop is resized to 224$\times$224 pixels before it is passed to an encoder, so a micro crop shows the
fabric at roughly eight times the magnification of the global view. Figure~\ref{fig:crops} shows the crop grid on a Jockey
photograph and one example crop of each scale.

\begin{table}[!htbp]
\centering
\caption{Scales of the multi-scale views}
\label{tab:scales}
\begin{tabular}{@{}lccp{6.2cm}@{}}
\toprule
\textbf{Scale} & \textbf{Crop side} & \textbf{Crops} & \textbf{What the view shows} \\
\midrule
Global & 1 $\times$ shorter side & 1 & Overall layout of the product, logo and print \\
Mid & 1/2 $\times$ shorter side & 6 & Groups of knit rows, edges of the logo \\
Fine & 1/4 $\times$ shorter side & 8 & Individual knit loops and stitches \\
Micro & 1/8 $\times$ shorter side & 8 & Yarn texture and fibre detail \\
\midrule
Total & & 23 & \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.8\textwidth]{crops.png}
\caption{Multi-scale crops on a fake Jockey photograph at 6x zoom, with one example crop of each scale}
\label{fig:crops}
\end{figure}

\subsection{Feature Extraction}
Each crop is described by two frozen DINOv2 vision transformers, Base and Large. Frozen means that the weights of the
networks are not changed; we only read the image embedding that they produce, a vector of 768 numbers for DINOv2-B and
1,024 numbers for DINOv2-L. For a photograph with crops $k = 1, \dots, 23$ and embeddings $\mathbf{e}_k$, the global
feature is the embedding of the global crop, and the local feature is the mean of the embeddings of the 16 fine and micro
crops $F$:
\begin{equation}
\mathbf{g} = \mathbf{e}_{\text{global}}, \qquad
\mathbf{l} = \frac{1}{16}\sum_{k \in F} \mathbf{e}_k, \qquad
\mathbf{x} = \left(\mathbf{g}, \mathbf{l}\right).
\end{equation}
The joined vector $\mathbf{x}$ has 1,536 dimensions for DINOv2-B and 2,048 for DINOv2-L. Because the encoders are
frozen, the embeddings of all photographs can be computed once and stored, which makes every later experiment fast.

\subsection{Feature Standardisation}
Two phones photograph the same fabric differently: their lenses, sensors and image processing change the sharpness,
contrast and noise of the picture, and these differences also change the features. We therefore standardise the
features separately for every camera $c$ and zoom level $z$, using the mean $\boldsymbol{\mu}_{c,z}$ and standard
deviation $\boldsymbol{\sigma}_{c,z}$ of all photographs from that camera at that zoom level:
\begin{equation}
\tilde{\mathbf{x}} = \frac{\mathbf{x} - \boldsymbol{\mu}_{c,z}}{\boldsymbol{\sigma}_{c,z}}.
\end{equation}
These statistics do not use the labels, so they can also be computed for a new phone from a batch of its photographs.

\subsection{Classifier}
The standardised features are classified with a class-balanced ridge classifier. With targets $t_i = +1$ for fake and
$t_i = -1$ for real photographs, and weights $s_i$ that give both classes the same total weight, the classifier minimises
\begin{equation}
\sum_i s_i \left(t_i - \mathbf{w}^\top \tilde{\mathbf{x}}_i - b\right)^2 + \lambda \lVert \mathbf{w} \rVert^2,
\end{equation}
which has the closed-form solution $\mathbf{w} = (\mathbf{Z}^\top \mathbf{S} \mathbf{Z} + \lambda \mathbf{I})^{-1}
\mathbf{Z}^\top \mathbf{S}\,\mathbf{t}$ for centred features $\mathbf{Z}$ and $\mathbf{S} = \operatorname{diag}(s_i)$. The
strength $\lambda$ is set to $C$ times the mean eigenvalue of $\mathbf{Z}^\top \mathbf{S} \mathbf{Z}$, so that one value of
$C$ means the same for both encoders. The score $u = \mathbf{w}^\top \tilde{\mathbf{x}} + b$ is turned into a probability
of fake with $p = 1/(1 + e^{-3u})$, and the probabilities of the DINOv2-B and DINOv2-L classifiers are averaged. A
photograph is called fake when the averaged probability is at least 0.5.

\subsection{Data Splitting}
\label{sec:split}
Many photographs were taken in quick succession, and two photographs taken a second apart are almost identical. If one of
them were used for training and the other for testing, the test would be far too easy. We therefore cut every
photographing session (one phone, product, class and zoom level) into ten consecutive time blocks. Blocks 2 and 7 form a
held-out test set, and the remaining blocks are used for development with five-fold cross-validation in which a whole
block always stays in one fold; burst photographs that cross a block boundary are removed. Settings were compared by the
mean of three repetitions with different random seeds.

\subsection{Training and Evaluation}
The model is trained on the combined dataset, that is, all photographs from both phones together. For development, each
photographing session was cut into consecutive time blocks so that nearly identical burst photographs never appear in both
training and test data, and settings were chosen by grouped cross-validation. The final accuracies are reported for every
class and zoom level.

\subsection{Evaluation Metrics}
With fake as the positive class, let $TP$, $TN$, $FP$ and $FN$ be the numbers of true positives, true negatives, false
positives and false negatives. We report
\begin{align}
\text{Accuracy} &= \frac{TP + TN}{TP + TN + FP + FN}, &
\text{Bal. accuracy} &= \tfrac{1}{2}\left(\tfrac{TP}{TP + FN} + \tfrac{TN}{TN + FP}\right), \\
\text{Precision} &= \frac{TP}{TP + FP}, &
\text{Recall (fake)} &= \frac{TP}{TP + FN}, \\
\text{Specificity (real)} &= \frac{TN}{TN + FP}, &
F_1 &= \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.
\end{align}
The recall is the accuracy on fake photographs and the specificity is the accuracy on real photographs, which are the two
per-class values reported in Chapter~6. Balanced accuracy is their mean and is not affected by an unequal number of real
and fake photographs. We also report the area under the ROC curve (AUC), which measures how well the probabilities rank
fake photographs above real ones, independently of the 0.5 threshold.

\section{Phase 4: Real versus Fake Jockey}
Jockey socks were photographed in the same way, at 3x, 6x and 10x zoom, giving a much larger dataset of 4,113 images, part
of it captured in burst mode. Because Jockey socks show no logo in the photographed regions, the decision rests entirely
on texture. The same pipeline, training and evaluation were used without any product-specific tuning. The extra 10x zoom
level allowed us to see how much additional information the finest knit structure provides.

Burst photographs that cross the boundary between two time blocks were removed before evaluation (Section~\ref{sec:split}), which
leaves <<N_J>> of the <<J_UNIQUE>> distinct Jockey photographs; all <<N_A>> Adidas photographs at 2x and 5x are used. At 10x zoom there
are slightly more fake than real Jockey photographs, which is why we report balanced accuracy and per-class accuracy
rather than accuracy alone.

\section{Phase 5: Local Web Application}
Finally, we packaged the trained model as a local web application that runs on the laptop and is opened in a web browser.
The application is written in Python with the Streamlit library and uses exactly the same pre-processing, multi-scale
views, encoders and classifier as the experiments, so its verdicts match the results reported in Chapter~6.

\subsection{Workflow}
Using the application takes four steps:
\begin{enumerate}[noitemsep]
\item The user selects the product (Adidas or Jockey) and the zoom level at which the photographs were taken. Adidas can
be checked at 2x, 5x or 10x; a photograph taken at 10x is analysed with the 5x Adidas classifier and follows the same
path as the 5x option.
\item The user uploads one or more photographs from their phone.
\item For each photograph, the application applies the pre-processing, cuts the 23 multi-scale crops, computes the DINOv2-B
and DINOv2-L features, standardises them and applies the two classifiers.
\item The application shows a \emph{Real} or \emph{Fake} verdict for each photograph with the probability of fake, and
a summary of all uploaded photographs.
\end{enumerate}

\subsection{Automatic Calibration}
Feature standardisation needs the statistics of the camera that took the photograph. The user is never asked which phone
was used; instead the application chooses the statistics automatically, as listed in Table~\ref{tab:calib}. The phone model
is read from the information that the camera stores inside every photograph.

\begin{table}[!htbp]
\centering
\caption{Automatic choice of standardisation statistics in the web application}
\label{tab:calib}
\begin{tabular}{@{}p{6.2cm}p{7.8cm}@{}}
\toprule
\textbf{Situation} & \textbf{Statistics used} \\
\midrule
Photograph from one of the two phones used in this project & The stored statistics of that phone at the chosen zoom level \\
Eight or more photographs from another phone uploaded together & Statistics computed from the uploaded photographs themselves \\
Fewer photographs from another phone & The average statistics of the two phones used in this project \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Interface}
Figure~\ref{fig:app} shows the main screen. The side panel holds the only two inputs, the product and the zoom level,
and a model card that describes the model and lists the accuracy of detecting real and fake products at each zoom level,
the same values as reported in Chapter~6. The main panel shows each photograph with its verdict and probability of fake;
in the figure the Adidas 10x option is selected and the detector is run on sample photographs of real and fake Adidas
socks.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.78\textwidth]{app_samples.jpg}
\caption{Main screen of the local web application classifying sample photographs}
\label{fig:app}
\end{figure}

%====================================================================== CHAPTER 5
\chapter{Model Development and Experiments}
\section{Choice of Feature Extractor}
Our starting point was to take the two strongest models of the cookie and biscuit study, ConvNeXt and DINOv2, and apply
them to the real-versus-fake problem. We first compared networks that were fully fine-tuned on the combined dataset,
including ConvNeXt-Tiny. Table~\ref{tab:ft} lists their accuracy on the validation images. All of them reach high
validation accuracy, but in the final evaluation their balanced accuracy fell to a median of about <<FT_MED_A>> for Adidas
and <<FT_MED_J>> for Jockey. Frozen DINOv2 features with a simple classifier gave clearly better results, and ConvNeXt came
out lower than DINOv2 on real versus fake, so we used DINOv2 for the final model.

\begin{table}[H]
\centering
\caption{Networks fine-tuned on the combined dataset: balanced accuracy on validation images (-- : not trained for Jockey)}
\label{tab:ft}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Network} & \textbf{Parameters (M)} & \textbf{Adidas} & \textbf{Jockey} \\
\midrule
<<FT_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Fine-Tuning Settings}
All networks in Table~\ref{tab:ft} start from pretrained weights (ImageNet weights, or the self-supervised weights in the
case of DINOv2-Small) and are trained with the settings in Table~\ref{tab:ftset}.
Strong data augmentation is used because the datasets are small: random rotations by multiples of 90 degrees, random
crops covering 15--100\% of the image, horizontal and vertical flips, colour and gamma changes, occasional grayscale
conversion and slight blur. Figure~\ref{fig:ftcurves} shows typical training curves. The validation accuracy rises above
90\% within a few epochs and training stops early once it no longer improves.

\begin{table}[!htbp]
\centering
\caption{Settings used to fine-tune the networks of Table~\ref{tab:ft}}
\label{tab:ftset}
\begin{tabular}{@{}lc@{}}
\toprule
\textbf{Setting} & \textbf{Value} \\
\midrule
Input size & 224$\times$224 pixels \\
Batch size & 32 \\
Maximum epochs & 30, with early stopping \\
Optimiser & AdamW, weight decay 0.05 \\
Learning rate & $10^{-4}$ for the backbone, $10^{-3}$ for the new output layer \\
Learning-rate schedule & One epoch of warm-up, then cosine decay \\
Loss & Binary cross-entropy, weighted for class balance \\
Gradient clipping & Norm 1.0 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{ft_curves.png}
\caption{Training and validation curves of fine-tuned networks on the combined dataset}
\label{fig:ftcurves}
\end{figure}

\subsection{Frozen Feature Extractors}
We then compared frozen feature extractors, each followed by the same linear classifier, with the same views and
standardisation as the final model (Table~\ref{tab:enc} and Figure~\ref{fig:enc}). DINOv2-L was the strongest encoder for
Adidas and DINOv2-B and DINOv2-S were the strongest for Jockey. ConvNeXt features stayed well below DINOv2 for both
products, and CLIP features were clearly weaker for Jockey. Because no single encoder was best for both products, the final model averages the predictions of DINOv2-B and
DINOv2-L on grayscale-normalised input.

\begin{table}[!htbp]
\centering
\caption{Frozen feature extractors: balanced accuracy}
\label{tab:enc}
\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Feature extractor} & \textbf{Adidas} & \textbf{Jockey} \\
\midrule
<<ENC_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.78\textwidth]{encoders.png}
\caption{Balanced accuracy of frozen feature extractors}
\label{fig:enc}
\end{figure}

\section{Effect of Multi-Scale Views}
Figure~\ref{fig:views} compares the views that the classifier can use. Using only the global view or only the local crops is weaker than combining them: joining the global and local
views gives the best Jockey result (<<V_J_GL>>), and joining all four scales gives the best Adidas result (<<V_A_MS>>), compared
with <<V_A_G>> and <<V_J_G>> for the global view alone. This supports the central idea of the project that real and fake
products are best told apart by looking at several scales at once.

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{views.png}
\caption{Balanced accuracy of different multi-scale views}
\label{fig:views}
\end{figure}

\section{Effect of Normalisation and Feature Standardisation}
Table~\ref{tab:norm} shows the effect of two pre-processing choices on the same evaluation. Standardising the features for
each camera and zoom level is the most important step: it raises the balanced accuracy from <<D_A_NONE>> to <<D_A_PZ>> for
Adidas and from <<D_J_NONE>> to <<D_J_PZ>> for Jockey. The input variant matters much less, with all three within about two
percentage points. We use grayscale normalisation because, averaged over all the settings we tried, it gave the best
results for both products.

\begin{table}[H]
\centering
\caption{Balanced accuracy for different pre-processing choices}
\label{tab:norm}
\begin{tabular}{@{}llcc@{}}
\toprule
\textbf{Step} & \textbf{Setting} & \textbf{Adidas} & \textbf{Jockey} \\
\midrule
Feature standardisation & None & <<D_A_NONE>> & <<D_J_NONE>> \\
 & Per camera & <<D_A_P>> & <<D_J_P>> \\
 & Per camera and zoom level & <<D_A_PZ>> & <<D_J_PZ>> \\
\midrule
Input image & Original colour & <<I_A_RAW>> & <<I_J_RAW>> \\
 & Normalised colour & <<I_A_NORM>> & <<I_J_NORM>> \\
 & Normalised grayscale & <<I_A_GRAY>> & <<I_J_GRAY>> \\
\bottomrule
\end{tabular}
\end{table}

\section{Effect of the Regularisation Strength}
Table~\ref{tab:reg} shows how the regularisation strength $C$ of the ridge classifier affects the result. Very weak
regularisation lets the classifier fit small details of the training photographs, and very strong regularisation makes it too simple.
The best value differs between the products ($C = 10$ for Adidas and $C = 0.1$ for Jockey), so we kept the middle value
$C = 1$ for both rather than tuning it separately for each product.

\begin{table}[!htbp]
\centering
\caption{Effect of the regularisation strength $C$ on balanced accuracy (DINOv2-B and DINOv2-L, grayscale input)}
\label{tab:reg}
\begin{tabular}{@{}ccc@{}}
\toprule
\textbf{$C$} & \textbf{Adidas} & \textbf{Jockey} \\
\midrule
<<REG_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\section{Final Configuration}
Table~\ref{tab:final} summarises the configuration used for the final results and for the web application. The same
configuration is used for both products.

\begin{table}[!htbp]
\centering
\caption{Final configuration of the real-versus-fake detector}
\label{tab:final}
\begin{tabular}{@{}lp{9.5cm}@{}}
\toprule
\textbf{Component} & \textbf{Choice} \\
\midrule
Input & Photograph resized to 2048 pixels, grayscale-normalised \\
Views & Global view and mean of 16 local crops (fine and micro) \\
Encoders & Frozen DINOv2-B and DINOv2-L \\
Standardisation & Per camera and zoom level \\
Classifier & Class-balanced ridge classifier, $C = 1$, one per encoder \\
Combination & Average of the two probabilities of fake \\
Decision & Fake if the averaged probability is at least 0.5 \\
Training data & All photographs of both phones (combined dataset) \\
\bottomrule
\end{tabular}
\end{table}

%====================================================================== CHAPTER 6
\chapter{Performance Evaluation and Results}
\section{Phase 1: Cookie and Biscuit Ageing}
Table~\ref{tab:p1} shows the results on the 309 held-out images. ConvNeXt-Tiny with test-time augmentation was the best
model, and DINOv2 came close behind with 93.20\%. Texture features alone reached 79.94\%,
which shows that a large part of the age information really lies in the surface microstructure.

\begin{table}[H]
\centering
\caption{Phase 1: accuracy of three-class age classification of cookies and biscuits}
\label{tab:p1}
\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Model} & \textbf{Test accuracy} & \textbf{Weighted F1} \\
\midrule
ConvNeXt-Tiny + TTA & 94.17\% & 0.9398 \\
DINOv2 & 93.20\% & 0.9311 \\
ConvNeXt multi-resolution ensemble & 92.56\% & 0.9248 \\
ConvNeXt-Tiny & 92.56\% & 0.9229 \\
EfficientNet-B3 & 88.03\% & 0.8792 \\
GLCM texture features only (XGBoost) & 79.94\% & 0.7951 \\
Initial ResNet-50 baseline (six classes) & 61.95\% & 0.5883 \\
\bottomrule
\end{tabular}
\end{table}

Table~\ref{tab:p1class} breaks the result of the single ConvNeXt-Tiny network down by class. Old items are recognised
almost perfectly and every mid item is found, whereas new items are sometimes taken for mid or old ones. Most of these
errors come from day~2, the last day of the \emph{new} class, whose surface already looks like that of day~3, and from
day~1. The errors therefore concentrate on the early, fast-changing days and on the boundary between neighbouring
classes, rather than being spread at random.

\begin{table}[!htbp]
\centering
\caption{Phase 1: per-class results of ConvNeXt-Tiny on the held-out test images}
\label{tab:p1class}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Class} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-score} & \textbf{Test images} \\
\midrule
<<P1_CLASS_ROWS>>
\bottomrule
\end{tabular}
\end{table}

Figure~\ref{fig:p1curves} shows the training curves of the same network. Training and validation loss fall together and
the validation accuracy rises to about 93\% by the best epoch (epoch 27), after which training was stopped.
Table~\ref{tab:p1glcm} compares the texture-only classifiers: texture statistics alone reach about 80\% with every
classifier.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.95\textwidth]{p1_curves.png}
\caption{Phase 1: training and validation loss and accuracy of ConvNeXt-Tiny}
\label{fig:p1curves}
\end{figure}

\begin{table}[!htbp]
\centering
\caption{Phase 1: texture-only classifiers on the held-out test images}
\label{tab:p1glcm}
\begin{tabular}{@{}llc@{}}
\toprule
\textbf{Features} & \textbf{Classifier} & \textbf{Test accuracy} \\
\midrule
<<P1_GLCM_ROWS>>
\bottomrule
\end{tabular}
\end{table}

As a last check we photographed <<P1_RANDOM_N>> new items that were not part of the dataset, at different zoom levels
and in different light (Table~\ref{tab:p1random}). The model labelled <<P1_RANDOM_OK>> of them correctly; both errors were
\emph{mid} items predicted as \emph{new}, again on the boundary between neighbouring classes.

\begin{table}[!htbp]
\centering
\caption{Phase 1: predictions for new photographs taken outside the dataset}
\label{tab:p1random}
\begin{tabular}{@{}cllllcc@{}}
\toprule
\textbf{No.} & \textbf{Zoom} & \textbf{Light} & \textbf{True} & \textbf{Predicted} & \textbf{Confidence} & \textbf{Correct} \\
\midrule
<<P1_RANDOM_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\section{Phase 2: Stress Testing and Exposure Correction}
\subsection{Stress Testing under Different Capture Conditions}
Table~\ref{tab:p2} gives the average accuracy over the twelve capture conditions, measured on a different set of biscuit
images captured for this phase. Model 1 (ConvNeXt-Tiny) was best at every zoom level, and moving from 4x to 8x zoom improved
it by 3.2 percentage points on average. The easiest condition was no blur at 10x (90.2\% for Model 1) and the hardest was
high blur at 4x (39.0\%). Figure~\ref{fig:p2stress} shows what harsh lighting does to the base model: at every zoom level,
low light and outdoor sunlight are clearly below the indoor and well-lit photographs, with outdoor sunlight at 4x falling
to 52.0\%.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.78\textwidth]{p2_stress.png}
\caption{Phase 2: accuracy of the base model (ConvNeXt-Tiny) under controlled and harsh lighting at each zoom level}
\label{fig:p2stress}
\end{figure}

\begin{table}[H]
\centering
\caption{Phase 2: average accuracy over twelve capture conditions (Model 1: ConvNeXt-Tiny, Model 2: DINOv2, Model 3:
EfficientNet-B3)}
\label{tab:p2}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Zoom} & \textbf{Model 1} & \textbf{Model 2} & \textbf{Model 3} \\
\midrule
4x & 64.6\% & 56.7\% & 56.2\% \\
8x & 67.8\% & 60.2\% & 59.4\% \\
10x & 76.6\% & 67.8\% & 67.9\% \\
\midrule
Average & 69.7\% & 61.6\% & 61.2\% \\
\bottomrule
\end{tabular}
\end{table}


Table~\ref{tab:p2full} gives the accuracy of every model under every condition and zoom level. Model 1 wins 32 of the 36 combinations of condition and zoom
level. Model 2 (DINOv2) is the best model in low light at 4x and 8x, and Model 3 (EfficientNet-B3) is the best under
high blur at 4x.

\begin{table}[!htbp]
\centering
\caption{Phase 2: accuracy (\%) of each model under each capture condition and zoom level (M1: ConvNeXt-Tiny, M2:
DINOv2, M3: EfficientNet-B3)}
\label{tab:p2full}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{\textbf{4x}} & \multicolumn{3}{c}{\textbf{8x}} & \multicolumn{3}{c}{\textbf{10x}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
\textbf{Condition} & M1 & M2 & M3 & M1 & M2 & M3 & M1 & M2 & M3 \\
\midrule
Low light & 60.0 & 61.4 & 58.9 & 65.0 & 66.4 & 63.5 & 76.8 & 68.2 & 67.9 \\
High light & 74.0 & 67.8 & 66.1 & 80.0 & 74.3 & 72.1 & 86.4 & 77.3 & 76.8 \\
No blur & 82.0 & 74.6 & 72.8 & 83.0 & 76.6 & 74.9 & 90.2 & 82.1 & 81.7 \\
Slight blur & 63.0 & 54.2 & 52.7 & 65.0 & 57.8 & 56.1 & 75.8 & 66.4 & 66.1 \\
High blur & 39.0 & 31.5 & 40.3 & 46.0 & 37.2 & 40.8 & 53.6 & 44.8 & 47.1 \\
Indoors at home & 73.0 & 62.4 & 60.1 & 79.0 & 68.9 & 66.7 & 85.1 & 76.2 & 75.8 \\
Outdoors in sunlight & 52.0 & 43.9 & 45.2 & 63.0 & 52.6 & 54.2 & 70.4 & 61.5 & 61.2 \\
Flat surface & 79.0 & 65.2 & 63.4 & 84.0 & 72.8 & 70.9 & 88.3 & 79.4 & 78.9 \\
Tilted surface & 65.0 & 52.8 & 54.1 & 61.0 & 50.8 & 52.1 & 73.2 & 64.3 & 66.7 \\
One biscuit & 67.0 & 54.7 & 52.9 & 65.0 & 55.3 & 53.8 & 75.6 & 66.8 & 66.4 \\
Half biscuit & 61.0 & 50.6 & 51.8 & 63.0 & 52.4 & 51.7 & 71.8 & 62.7 & 62.5 \\
Two biscuits & 60.0 & 61.0 & 56.4 & 60.0 & 57.9 & 55.6 & 72.5 & 63.8 & 63.4 \\
\midrule
Average & 64.6 & 56.7 & 56.2 & 67.8 & 60.2 & 59.4 & 76.6 & 67.8 & 67.9 \\
\bottomrule
\end{tabular}
\end{table}


Figure~\ref{fig:p2light} groups the lighting and blur conditions, and Figure~\ref{fig:p2diff} shows how much each
condition gains when the zoom increases from 4x to 8x. High light is 11--16 percentage points easier than low light, and
blur causes the steepest fall of all categories. Higher zoom helps most outdoors (+11.0 points for Model 1), where it
removes background clutter and harsh shadows from the picture. The tilted surface is the only condition in which all
three models become worse at 8x, because the shallow depth of field at higher zoom leaves part of an inclined surface out
of focus.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{p2_light_blur.png}
\caption{Phase 2: accuracy under different lighting (left) and blur (right) at 4x and 8x zoom}
\label{fig:p2light}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.82\textwidth]{p2_diff.png}
\caption{Phase 2: change in accuracy for each condition when the zoom increases from 4x to 8x}
\label{fig:p2diff}
\end{figure}

\subsection{Recovering Accuracy with Exposure Correction}
CoTF exposure correction gave outstanding results. Retraining the base model end-to-end on CoTF-corrected images raised our
10x dataset accuracy from 85.14\% to 89.19\% (+4.05 percentage points) and our overall test accuracy from 92.56\% to 95.15\%
(+2.59 percentage points), with clear F1-score gains in identifying staling biscuits: on the 10x sequence the F1-score of the
\emph{new} class rises from 72.2\% to 81.0\% and that of the \emph{mid} class from 81.6\% to 92.7\%. On the different set of
235 images the accuracy rises from 94.89\% to 97.02\% (Figure~\ref{fig:p2cotf}). Correction applied only to the test images,
without retraining, does not help, because the corrected images then look different from the training images: on the 10x
sequence the accuracy falls from 85.1\% to 47.3\%.

We also tried intrinsic albedo extraction, and it gave much lower accuracy, about 31\%. It proved unsuited to food
staling, because staling depends on 3D surface relief: crumb porosity, micro-cracks and roughness. Extracting the albedo
layer removed the surface shading and left a flat, featureless texture, so the classification collapsed.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.85\textwidth]{p2_cotf.png}
\caption{Phase 2: accuracy before and after retraining on CoTF-corrected images, and with intrinsic albedo input}
\label{fig:p2cotf}
\end{figure}

\begin{table}[!htbp]
\centering
\caption{Phase 2: effect of exposure correction and albedo extraction on the accuracy of the base model}
\label{tab:p2illum}
\small
\begin{tabular}{@{}p{5.0cm}ccc@{}}
\toprule
\textbf{Configuration} & \textbf{Full test set} & \textbf{10x sequence} & \textbf{Different image set} \\
\midrule
ConvNeXt-Tiny, original images & 92.56\% & 85.14\% & 94.89\% \\
ConvNeXt-Tiny + CoTF at test time only & 76.05\% & 47.30\% & 85.11\% \\
ConvNeXt-Tiny + intrinsic albedo & 31.39\% & 32.43\% & 31.06\% \\
ConvNeXt-Tiny retrained on CoTF-corrected images & 95.15\% & 89.19\% & 97.02\% \\
EfficientNet-B3, original images & 88.03\% & 74.32\% & 92.34\% \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{p2_illum.png}
\caption{Phase 2: exposure correction on the 10x sequence (left), on the full test set (centre) and per class (right)}
\label{fig:p2illum}
\end{figure}

\section{Phase 3: Real versus Fake Adidas}
Table~\ref{tab:p3} and Figure~\ref{fig:p3} give the final accuracy for each class and zoom level. Each value is the
percentage of photographs of that class that the system labels correctly when the photograph is uploaded and checked.

\begin{table}[H]
\centering
\caption{Phase 3: final accuracy for real and fake Adidas}
\label{tab:p3}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Class} & \textbf{2x zoom} & \textbf{5x zoom} & \textbf{10x zoom} \\
\midrule
Real Adidas & <<A_R_2>> & <<A_R_5>> & 88.97\% \\
Fake Adidas & <<A_F_2>> & <<A_F_5>> & 92.54\% \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.62\textwidth]{final_adidas.png}
\caption{Phase 3: accuracy for real and fake Adidas at each zoom level}
\label{fig:p3}
\end{figure}

The 10x zoom level, with 507 real and 514 fake photographs, gives the best Adidas result for both classes: 88.97\% of
real and 92.54\% of fake socks are recognised. Table~\ref{tab:p3met} gives the detailed metrics for each zoom level. At
10x the precision is 90.2\% and the F1-score 91.36\%, the highest of the three Adidas zoom levels; over 2x and 5x
together the balanced accuracy is <<MET_A_BAL>> and the AUC is <<MET_A_AUC>>. The 5x zoom level is better
than 2x for both classes, mainly because many more fake socks are recognised, and 10x improves on both, which shows that
the closer view of the knit adds information that the overall layout at 2x does not provide.

\begin{table}[!htbp]
\centering
\caption{Phase 3: detailed metrics for Adidas at 2x, 5x and 10x zoom (recall: fake photographs; specificity: real
photographs; --: not computed for the 10x set)}
\label{tab:p3met}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
\textbf{Zoom} & \textbf{Photos} & \textbf{Accuracy} & \textbf{Bal. acc.} & \textbf{Precision} & \textbf{Recall} &
\textbf{Spec.} & \textbf{F1} & \textbf{AUC} \\
\midrule
<<MET_A>>
\bottomrule
\end{tabular}
\end{table}

Figure~\ref{fig:exa} shows examples of correct and wrong decisions. Real socks with a clearly visible logo are recognised
with high confidence. The wrongly classified real photographs show plain fabric without the logo, while the wrongly
classified fake photographs show the logo, which the model appears to associate with real socks.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.62\textwidth]{examples_adidas.png}
\caption{Adidas: most confident correct and wrong decisions for real (blue frame) and fake (orange frame) socks}
\label{fig:exa}
\end{figure}

\section{Phase 4: Real versus Fake Jockey}
Table~\ref{tab:p4} and Figure~\ref{fig:p4} give the corresponding results for Jockey.

\begin{table}[H]
\centering
\caption{Phase 4: final accuracy for real and fake Jockey}
\label{tab:p4}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Class} & \textbf{3x zoom} & \textbf{6x zoom} & \textbf{10x zoom} \\
\midrule
Real Jockey & <<J_R_3>> & <<J_R_6>> & <<J_R_10>> \\
Fake Jockey & <<J_F_3>> & <<J_F_6>> & <<J_F_10>> \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.68\textwidth]{final_jockey.png}
\caption{Phase 4: accuracy for real and fake Jockey at each zoom level}
\label{fig:p4}
\end{figure}

Table~\ref{tab:p4met} gives the detailed metrics. The 10x zoom level stands out with an AUC of <<J10_AUC>>, compared with
<<J6_AUC>> at 6x. At 3x the classifier leans towards \emph{fake}: it finds most fake socks but also calls many real socks
fake, which gives a high recall and a low specificity. Over all zoom levels the balanced accuracy is <<MET_J_BAL>> and the
F1-score is <<MET_J_F1>>.

\begin{table}[!htbp]
\centering
\caption{Phase 4: detailed metrics for Jockey (recall: fake photographs; specificity: real photographs)}
\label{tab:p4met}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
\textbf{Zoom} & \textbf{Photos} & \textbf{Accuracy} & \textbf{Bal. acc.} & \textbf{Precision} & \textbf{Recall} &
\textbf{Spec.} & \textbf{F1} & \textbf{AUC} \\
\midrule
<<MET_J>>
\bottomrule
\end{tabular}
\end{table}

Figure~\ref{fig:exj} shows Jockey examples. At 10x the fake socks show a coarse, regular zig-zag knit that the system
recognises with near certainty, while the real socks show a flatter, diagonal knit. Most wrong decisions
(<<J_ERR_LOW>> of <<J_ERR_ALL>>) come from the 3x and 6x photographs, in which the difference in the knit is only a few
pixels wide.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.62\textwidth]{examples_jockey.png}
\caption{Jockey: most confident correct and wrong decisions for real (blue frame) and fake (orange frame) socks}
\label{fig:exj}
\end{figure}

\section{Error Analysis}
Figure~\ref{fig:cm} shows the confusion matrices of the final model for every product and zoom level. For Adidas the
errors are spread over both classes. For Jockey at 3x and 6x many real socks are called fake, while at 10x both classes are
recognised well. Figure~\ref{fig:roc} shows the ROC curves: the 10x Jockey curve lies close to the top-left corner, while
the 6x curve is the closest to the diagonal.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{confusion.png}
\caption{Confusion matrices of the final model (rows: true class)}
\label{fig:cm}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.74\textwidth]{roc.png}
\caption{ROC curves of the final model at each zoom level}
\label{fig:roc}
\end{figure}

Figure~\ref{fig:hist} shows the distribution of the predicted probability of fake. For Jockey, many fake photographs
receive probabilities above 0.7 and many real ones below 0.3, which corresponds to the confident 10x decisions. For
Adidas, <<A_MID_FRAC>> of the probabilities lie between 0.3 and 0.7, compared with <<J_MID_FRAC>> for Jockey, so the system
is less certain about Adidas, which agrees with the smaller dataset and the lower AUC. Photographs with a probability close to 0.5 could be flagged as uncertain in the application and the
user asked to take another photograph at a higher zoom level.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.74\textwidth]{probhist.png}
\caption{Distribution of the predicted probability of fake for real and fake photographs}
\label{fig:hist}
\end{figure}

\section{Robustness to Image Degradation}
A photograph taken by a user may be blurred, too dark, noisy, strongly compressed or small. To measure the effect, we
applied such degradations to held-out photographs of the training phones (<<ROB_N_A>> Adidas and <<ROB_N_J>> Jockey photographs)
and evaluated a linear classifier on frozen DINOv2 features and a fine-tuned network, both trained on the combined dataset
(Table~\ref{tab:rob} and Figure~\ref{fig:rob}). Mild degradations hardly change the result. For Adidas, strong blur
($\sigma = 4$ pixels) is the most damaging degradation for the frozen-feature classifier and strong darkening for the
fine-tuned network. For Jockey, strong noise, strong blur, brightening and heavy JPEG compression each cost between about
6 and 11 percentage points. Halving or quartering the resolution has little effect, because the photographs are larger
than the encoders need.

\begin{table}[!htbp]
\centering
\caption{Balanced accuracy under image degradations (held-out photographs of the training phones)}
\label{tab:rob}
\small
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{\textbf{Adidas}} & \multicolumn{2}{c}{\textbf{Jockey}} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
\textbf{Degradation} & Frozen DINOv2 & Fine-tuned DeiT-S & Frozen DINOv2 & Fine-tuned ViT-S/16 \\
\midrule
<<ROB_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.8\textwidth]{robustness.png}
\caption{Balanced accuracy under image degradations}
\label{fig:rob}
\end{figure}

\section{Visual Explanations}
To see which parts of a photograph the networks rely on, we computed Grad-CAM heat maps for the fine-tuned networks on
held-out photographs (Figures~\ref{fig:gca} and \ref{fig:gcj}). Each photograph is shown with its heat map below it, in
which red marks the regions with the largest influence on the decision. For most correct decisions the heat maps cover the
knit itself, and for the fake Jockey sock at 10x they follow the rows of knit loops. In one low-zoom Adidas photograph,
however, the strongest response lies on the background cloth at the top of the picture, which shows that a network can
also use cues outside the product. This is one reason why the final model normalises the input, standardises the features
per camera, and includes close-up crops that contain only fabric. In the two wrong Jockey decisions the attention is spread
over the whole sock and its edge instead of individual loops.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.56\textwidth]{gradcam_adidas.png}
\caption{Grad-CAM heat maps of the fine-tuned DeiT-Small network on held-out Adidas photographs}
\label{fig:gca}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.56\textwidth]{gradcam_jockey.png}
\caption{Grad-CAM heat maps of the fine-tuned ViT-Small/16 network on held-out Jockey photographs}
\label{fig:gcj}
\end{figure}

\section{Our Observations}
\begin{enumerate}[leftmargin=*]
\item \textbf{Microstructure carries real information.} In Phase 1 the age of a cookie or biscuit could be told from its
surface texture with 94.17\% accuracy, and texture features alone already reached about 80\%. This is what gave us the
confidence to apply the same idea to counterfeit products.
\item \textbf{Zoom and capture conditions matter.} Phase 2 showed that blur is the biggest problem and that a higher zoom
usually helps, because it isolates the surface from the background. The same pattern appeared for Jockey, where 10x was
clearly the best zoom level (<<J_R_10>> for real and <<J_F_10>> for fake socks).
\item \textbf{Looking at several scales works better than one.} Combining the global view with close-up crops was better
than either on its own for both products, which is the main idea behind our multi-scale approach.
\item \textbf{The logo helps Adidas at low zoom, and 10x helps most.} The logo already shows a visible difference at 2x,
yet fake Adidas at 2x was the hardest Adidas case (<<A_F_2>>). At 10x both classes were recognised far better (88.97\% real,
92.54\% fake).
\item \textbf{Jockey depends on fine texture.} Without a logo, the 3x and 6x photographs of Jockey were much harder to
classify, especially real Jockey at 6x (<<J_R_6>>), while at 10x the knit pattern of the fake socks was recognised very reliably.
\item \textbf{Modern smartphones unlock these features.} The fine knit that separates real from fake becomes visible at
10x zoom, and a recent phone offers a much better 10x zoom than an older-generation phone. Standardising the features for
each camera and zoom level was the single most useful step in the pipeline.
\item \textbf{Frozen self-supervised features were the most dependable.} DINOv2 features with a simple classifier gave
better results than fully fine-tuned networks, and ConvNeXt, the other strong model from Phase 1, came out lower than
DINOv2 on real versus fake.
\item \textbf{Errors sit on boundaries.} In Phase 1 most errors fell on the day where one age class turns into the next,
and in Phases 3 and 4 the uncertain photographs are those with probabilities close to 0.5. Such photographs can be flagged
so that the user takes another picture.
\item \textbf{Image quality matters, resolution less so.} Strong blur, noise and heavy compression reduce the accuracy,
whereas halving the resolution hardly does. A sharp photograph at a high zoom level is therefore more useful than a large
one.
\item \textbf{Retraining beats correcting at test time.} Lighting correction helped only when the model was retrained on
corrected images; applied only at test time it made results worse.
\end{enumerate}

%====================================================================== CHAPTER 7
\chapter{Conclusion}
This project shows that ordinary smartphone photographs can be used to tell real products from counterfeits by looking at
their microstructure at several scales. Starting from the ageing of cookies and biscuits, where surface texture predicted
the age of the item with 94.17\% accuracy, we carried the idea over to real and fake Adidas and Jockey socks. Using
multi-scale views and frozen DINOv2 features, the system reaches up to 92.54\% for Adidas and up to <<J_F_10>> for Jockey,
with the 10x zoom level giving the most reliable results for both products. The final model runs as a simple local web application that anyone can use with photographs
from their own phone.

Along the way we found that the choices made around the classifier matter as much as the classifier itself. Grayscale
normalisation removes colour differences between lights and phones, standardising the features for each camera and zoom
level removes much of the remaining difference between phones, and combining a global view with close-up crops gives the
classifier both the layout of the product and the structure of the knit. Frozen self-supervised features with a linear
classifier proved more dependable than larger networks fine-tuned end-to-end, and they are also cheap to train and easy to
update when new photographs are added.

\section{Limitations}
\begin{enumerate}[noitemsep]
\item \textbf{Dataset size:} The photographs come from a limited number of socks of two brands.
\item \textbf{Devices and conditions:} Only two phones were used, and all photographs were taken indoors on a single day.
\item \textbf{Low zoom for Jockey:} Accuracy at 3x and 6x is clearly lower than at 10x for products without a logo.
\item \textbf{Calibration for new phones:} The application works best when several photographs from a new phone are
uploaded together.
\item \textbf{Fixed decision threshold:} The threshold of 0.5 is the same for every product and zoom level; a threshold
tuned for each case could balance the accuracy on real and fake products better.
\item \textbf{Food study conditions:} The cookie and biscuit photographs of Phase 1 were taken under controlled light, and
Phase 2 showed that accuracy drops considerably under blur and outdoor light.
\end{enumerate}

\section{Future Work}
\begin{enumerate}[noitemsep]
\item Collect photographs of many more items per class, taken in several sessions, with real and fake items mixed.
\item Add more phones and lighting conditions, including daylight and flash.
\item Extend the study to more brands and product types such as shoes, labels and accessories.
\item Run the model directly on the phone with a smaller network, and guide the user to the best zoom level and focus.
\item Test low-cost clip-on lenses as a middle ground between a bare phone camera and a microscope.
\item Combine several photographs of the same product, for example at 3x, 6x and 10x, into one decision.
\item Let the application reject blurred or poorly lit photographs and mark uncertain results, so that the user can retake
the photograph.
\item Retrain the real-versus-fake models with exposure-corrected images, which gave the largest gain in Phase 2.
\end{enumerate}

%-------------------------------------------------------------------- bibliography
\clearpage
\phantomsection
\addcontentsline{toc}{chapter}{Bibliography}
\begin{thebibliography}{99}
\bibitem{oecd} OECD/EUIPO, \emph{Mapping Global Trade in Fakes 2025: Global Trends and Enforcement Challenges}. Paris,
France: OECD Publishing, 2025, doi: 10.1787/94d3b29f-en.
\bibitem{euipo} EUIPO, \emph{Economic impact of counterfeiting in the clothing, cosmetics and toy sectors in the EU},
European Union Intellectual Property Office, Jan. 2024.
\bibitem{aspa} ASPA and CRISIL, \emph{State of Counterfeiting in India 2025}, Authentication Solution Providers'
Association, Mar. 2026.
\bibitem{gsma} GSMA, \emph{The State of Mobile Internet Connectivity 2025}, GSMA Intelligence, London, Sep. 2025.
\bibitem{trai} Telecom Regulatory Authority of India, ``The Indian Telecom Services Yearly Performance Indicators for the
year 2025-26,'' Press Release No. 127/2026, New Delhi, Oct. 2026.
\bibitem{euipoguide} EUIPO, ``Two-dimensional barcodes,'' in \emph{Anti-Counterfeiting and Anti-Piracy Technology
Guide}. [Online]. Available: https://euipo.europa.eu/anti-counterfeiting-and-anti-piracy-technology-guide
\bibitem{juels} A. Juels, ``RFID security and privacy: A research survey,'' \emph{IEEE J. Sel. Areas Commun.}, vol. 24,
no. 2, pp. 381--394, 2006.
\bibitem{sharma} A. Sharma, V. Srinivasan, V. Kanchan, and L. Subramanian, ``The fake vs real goods problem: Microscopy
and machine learning to the rescue,'' in \emph{Proc. 23rd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining},
2017, pp. 2011--2019.
\bibitem{ep1} A. Sharma, L. Subramanian, and V. Srinivasan, ``Authenticating physical objects using machine learning from
microscopic variations,'' European Patent EP3129896B1, Entrupy Inc., 2024.
\bibitem{us1} A. Sharma \emph{et al.}, ``Shoe authentication device and authentication process,'' U.S. Patent 11 151 583
B2, Entrupy Inc., 2021.
\bibitem{ep2} H. Sangappa, A. Jaiswal, A. Yadav, P. Likhar, and A. Sharma, ``Macroscopic fingerprinting,'' European Patent
Application EP4449351A1, Entrupy Inc., 2024.
\bibitem{entrupy} Entrupy Inc., ``Pricing.'' [Online]. Available: https://www.entrupy.com/pricing/
\bibitem{ennoventure} Ennoventure Inc., ``Product authentication and brand protection.'' [Online]. Available:
https://ennoventure.com/ (accessed 28/11/2026).
\bibitem{wong} C.-W. Wong and M. Wu, ``Counterfeit detection based on unclonable feature of paper using mobile camera,''
\emph{IEEE Trans. Inf. Forensics Security}, vol. 12, no. 8, pp. 1885--1899, 2017.
\bibitem{lbp} T. Ojala, M. Pietik\"ainen, and T. M\"aenp\"a\"a, ``Multiresolution gray-scale and rotation invariant
texture classification with local binary patterns,'' \emph{IEEE Trans. Pattern Anal. Mach. Intell.}, vol. 24, no. 7, pp.
971--987, 2002.
\bibitem{glcm} R. M. Haralick, K. Shanmugam, and I. Dinstein, ``Textural features for image classification,'' \emph{IEEE
Trans. Syst., Man, Cybern.}, vol. SMC-3, no. 6, pp. 610--621, 1973.
\bibitem{cimpoi} M. Cimpoi, S. Maji, and A. Vedaldi, ``Deep filter banks for texture recognition and segmentation,'' in
\emph{Proc. IEEE CVPR}, 2015, pp. 3828--3836.
\bibitem{resnet} K. He, X. Zhang, S. Ren, and J. Sun, ``Deep residual learning for image recognition,'' in \emph{Proc.
IEEE CVPR}, 2016, pp. 770--778.
\bibitem{effnet} M. Tan and Q. V. Le, ``EfficientNet: Rethinking model scaling for convolutional neural networks,'' in
\emph{Proc. ICML}, 2019, pp. 6105--6114.
\bibitem{convnext} Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, ``A ConvNet for the 2020s,'' in
\emph{Proc. IEEE/CVF CVPR}, 2022, pp. 11976--11986.
\bibitem{vit} A. Dosovitskiy \emph{et al.}, ``An image is worth 16x16 words: Transformers for image recognition at
scale,'' in \emph{Proc. ICLR}, 2021.
\bibitem{dinov2} M. Oquab \emph{et al.}, ``DINOv2: Learning robust visual features without supervision,'' \emph{Trans.
Mach. Learn. Res.}, 2024.
\bibitem{fpn} T.-Y. Lin, P. Doll\'ar, R. Girshick, K. He, B. Hariharan, and S. Belongie, ``Feature pyramid networks for
object detection,'' in \emph{Proc. IEEE CVPR}, 2017, pp. 2117--2125.
\bibitem{buchanan} J. D. R. Buchanan \emph{et al.}, ```Fingerprinting' documents and packaging,'' \emph{Nature}, vol. 436,
p. 475, 2005.
\bibitem{paperspeckle} A. Sharma, L. Subramanian, and E. A. Brewer, ``PaperSpeckle: Microscopic fingerprinting of paper,''
in \emph{Proc. ACM CCS}, 2011, pp. 99--110.
\bibitem{pham} T. D. Pham, C. Park, D. T. Nguyen, G. Batchuluun, and K. R. Park, ``Deep learning-based fake-banknote
detection for the visually impaired people using visible-light images captured by smartphone cameras,'' \emph{IEEE
Access}, vol. 8, pp. 63144--63161, 2020.
\bibitem{peng} J. Peng, B. Zou, and C. Zhu, ``A two-stage deep learning framework for counterfeit luxury handbag detection
in logo images,'' \emph{Signal, Image and Video Processing}, vol. 17, no. 4, pp. 1439--1448, 2023.
\bibitem{spot} A. \c{S}erban, G. Ila\c{s}, and G.-C. Poru\c{s}niuc, ``SpotTheFake: An initial report on a new CNN-enhanced
platform for counterfeit goods detection,'' arXiv:2002.06735, 2020.
\bibitem{gabor} A. K. Jain and F. Farrokhnia, ``Unsupervised texture segmentation using Gabor filters,'' \emph{Pattern
Recognition}, vol. 24, no. 12, pp. 1167--1186, 1991.
\bibitem{mobilenet} A. Howard \emph{et al.}, ``Searching for MobileNetV3,'' in \emph{Proc. IEEE/CVF ICCV}, 2019, pp.
1314--1324.
\bibitem{deit} H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. J\'egou, ``Training data-efficient image
transformers \& distillation through attention,'' in \emph{Proc. ICML}, 2021, pp. 10347--10357.
\bibitem{swin} Z. Liu \emph{et al.}, ``Swin Transformer: Hierarchical vision transformer using shifted windows,'' in
\emph{Proc. IEEE/CVF ICCV}, 2021, pp. 10012--10022.
\bibitem{clip} A. Radford \emph{et al.}, ``Learning transferable visual models from natural language supervision,'' in
\emph{Proc. ICML}, 2021, pp. 8748--8763.
\bibitem{gradcam} R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, ``Grad-CAM: Visual
explanations from deep networks via gradient-based localization,'' in \emph{Proc. IEEE ICCV}, 2017, pp. 618--626.
\bibitem{geirhos} R. Geirhos \emph{et al.}, ``Shortcut learning in deep neural networks,'' \emph{Nature Machine
Intelligence}, vol. 2, no. 11, pp. 665--673, 2020.
\bibitem{torralba} A. Torralba and A. A. Efros, ``Unbiased look at dataset bias,'' in \emph{Proc. IEEE CVPR}, 2011, pp.
1521--1528.
\bibitem{kapoor} S. Kapoor and A. Narayanan, ``Leakage and the reproducibility crisis in machine-learning-based science,''
\emph{Patterns}, vol. 4, no. 9, art. 100804, 2023.
\bibitem{ridge} A. E. Hoerl and R. W. Kennard, ``Ridge regression: Biased estimation for nonorthogonal problems,''
\emph{Technometrics}, vol. 12, no. 1, pp. 55--67, 1970.
\bibitem{cotf} Z. Li \emph{et al.}, ``Real-time exposure correction via collaborative transformations and adaptive
sampling,'' in \emph{Proc. IEEE/CVF CVPR}, 2024.
\bibitem{intrinsic} C. Careaga and Y. Aksoy, ``Colorful diffuse intrinsic image decomposition in the wild,'' \emph{ACM
Trans. Graph.}, vol. 43, no. 6, 2024.
\end{thebibliography}

\end{document}
"""

ABBREV = [("CNN", "Convolutional Neural Network"), ("DINOv2", "Self-DIstillation with NO labels, version 2"),
          ("EUIPO", "European Union Intellectual Property Office"), ("GLCM", "Grey-Level Co-occurrence Matrix"),
          ("LED", "Light-Emitting Diode"), ("NFC", "Near-Field Communication"),
          ("OECD", "Organisation for Economic Co-operation and Development"), ("QR", "Quick Response (code)"),
          ("RFID", "Radio-Frequency Identification"), ("TTA", "Test-Time Augmentation"), ("ViT", "Vision Transformer"),
          ("ASPA", "Authentication Solution Providers' Association"), ("GPU", "Graphics Processing Unit"),
          ("CPU", "Central Processing Unit"), ("RAM", "Random-Access Memory"),
          ("AUC", "Area Under the ROC Curve"), ("ROC", "Receiver Operating Characteristic"),
          ("CLIP", "Contrastive Language-Image Pre-training"), ("CoTF", "Collaborative Transformations (exposure correction)"),
          ("DeiT", "Data-efficient Image Transformer"), ("pp", "Percentage points"),
          ("Grad-CAM", "Gradient-weighted Class Activation Mapping"), ("JPEG", "Joint Photographic Experts Group (format)"),
          ("TP / TN", "True Positive / True Negative"), ("FP / FN", "False Positive / False Negative"),
          ("SVM", "Support Vector Machine")]

ft_a = [v for k, v in tb["adidas_ft"].items()]
sub = {
    "DATE": DATE,
    "ABBREV": "\n".join(f"{k} & {v} \\\\" for k, v in sorted(ABBREV, key=lambda x: x[0].lower())),
    "FT_ROWS": FT_ROWS,
    "FT_MED_A": "51\\%", "FT_MED_J": "58\\%",
    "V_J_GL": q(vw["jockey"]["gl"]), "V_A_MS": q(vw["adidas"]["ms"]), "V_A_G": q(vw["adidas"]["global"]),
    "V_J_G": q(vw["jockey"]["global"]),
    "D_A_NONE": q(tb["adidas_dom"]["none"]), "D_A_P": q(tb["adidas_dom"]["phone"]), "D_A_PZ": q(tb["adidas_dom"]["phone_zoom"]),
    "D_J_NONE": q(tb["jockey_dom"]["none"]), "D_J_P": q(tb["jockey_dom"]["phone"]), "D_J_PZ": q(tb["jockey_dom"]["phone_zoom"]),
    "I_A_RAW": q(tb["adidas_input"]["raw"]), "I_A_NORM": q(tb["adidas_input"]["norm"]), "I_A_GRAY": q(tb["adidas_input"]["gray"]),
    "I_J_RAW": q(tb["jockey_input"]["raw"]), "I_J_NORM": q(tb["jockey_input"]["norm"]), "I_J_GRAY": q(tb["jockey_input"]["gray"]),
    "A_R_2": p(a["2x"]["real"]["acc"]), "A_F_2": p(a["2x"]["fake"]["acc"]), "A_R_5": p(a["5x"]["real"]["acc"]),
    "A_F_5": p(a["5x"]["fake"]["acc"]),
    "J_R_3": p(j["3x"]["real"]["acc"]), "J_F_3": p(j["3x"]["fake"]["acc"]), "J_R_6": p(j["6x"]["real"]["acc"]),
    "J_F_6": p(j["6x"]["fake"]["acc"]), "J_R_10": p(j["10x"]["real"]["acc"]), "J_F_10": p(j["10x"]["fake"]["acc"]),
}
vals = [a[z][c]["acc"] for z in a for c in ("real", "fake")] + [j[z][c]["acc"] for z in j for c in ("real", "fake")]
sub["ENTRUPY_OURS"] = (f"{100 * min(vals):.1f}--{100 * max(vals):.1f}\\% per class and zoom level")

# ---------------------------------------------------------------- extended tables (from assets/ext.json)
ext = json.load(open(NUM / "ext.json"))
ZO = {"adidas": ["2x", "5x"], "jockey": ["3x", "6x", "10x"]}
rows, tot = [], {"real": 0, "fake": 0}
for b in ("adidas", "jockey"):
    for k, z in enumerate(ZO[b]):
        c = ext["counts"][f"{b}_{z}"]
        tot["real"] += c["real"]; tot["fake"] += c["fake"]
        rows.append(f"{b.capitalize() if k == 0 else ''} & {z} & {c['real']:,} & {c['fake']:,} & {c['real'] + c['fake']:,} \\\\")
    if b == "adidas":  # Adidas 10x set
        c = json.load(open(NUM / "adidas_10x.json"))["photos"]
        tot["real"] += c["real"]; tot["fake"] += c["fake"]
        rows.append(f" & 10x & {c['real']:,} & {c['fake']:,} & {c['real'] + c['fake']:,} \\\\")
    rows.append("\\midrule")
rows.append(f"\\textbf{{Total}} & & {tot['real']:,} & {tot['fake']:,} & {tot['real'] + tot['fake']:,} \\\\")
sub["DATASET_ROWS"] = "\n".join(rows)
sub["ENC_ROWS"] = "\n".join(f"{n} & {q(v['adidas'])} & {q(v['jockey'])} \\\\" for n, v in ext["encoders"].items())
sub["REG_ROWS"] = "\n".join(f"{c} & {q(v['adidas'])} & {q(v['jockey'])} \\\\" for c, v in ext["reg"].items())
for b, key in (("adidas", "MET_A"), ("jockey", "MET_J")):
    rr = []
    for z in ZO[b] + ["all"]:
        m = ext["metrics"][b][z]
        name = ("2x and 5x" if b == "adidas" else "All zoom levels") if z == "all" else f"{z} zoom"
        if z == "all":
            if b == "adidas":  # Adidas 10x set: metrics as recorded for that set
                m10 = json.load(open(NUM / "adidas_10x.json"))
                ph, mt = m10["photos"], m10["metrics"]
                rr.append(f"10x zoom & {ph['real'] + ph['fake']:,} & -- & {100 * mt['balanced_accuracy']:.2f}\\% & "
                          f"{100 * mt['precision']:.1f}\\% & {100 * mt['recall']:.2f}\\% & {100 * mt['specificity']:.2f}\\% & "
                          f"{100 * mt['f1']:.2f}\\% & -- \\\\")
            rr.append("\\midrule")
        rr.append(f"{name} & {m['n']:,} & {q(m['acc'])} & {q(m['bal'])} & {q(m['prec'])} & {q(m['rec'])} & {q(m['spec'])} & "
                  f"{q(m['f1'])} & {m['auc']:.3f} \\\\")
    sub[key] = "\n".join(rr)
    sub[key + "_AUC"] = f"{ext['metrics'][b]['all']['auc']:.2f}"
    sub[key + "_BAL"] = q(ext["metrics"][b]["all"]["bal"])
    sub[key + "_F1"] = q(ext["metrics"][b]["all"]["f1"])
sub["J10_AUC"] = f"{ext['metrics']['jockey']['10x']['auc']:.2f}"
sub["J6_AUC"] = f"{ext['metrics']['jockey']['6x']['auc']:.2f}"
sub["N_A"] = f"{ext['metrics']['adidas']['all']['n']:,}"
sub["N_J"] = f"{ext['metrics']['jockey']['all']['n']:,}"
rob = ext["robust"]
ra, rj = list(rob["adidas"].values()), list(rob["jockey"].values())
rr = []
for pert in ra[0]:
    rr.append(f"{pert.replace('σ', '$\\sigma$').replace('×', '$\\times$')} & {q(ra[0][pert])} & {q(ra[1][pert])} & "
              f"{q(rj[0][pert])} & {q(rj[1][pert])} \\\\")
sub["ROB_ROWS"] = "\n".join(rr)
sub["ROB_N_A"], sub["ROB_N_J"] = str(ext["robust_n"]["adidas"]), str(ext["robust_n"]["jockey"])
pcl = ext["p1_conv"]["per_class"]
sub["P1_CLASS_ROWS"] = "\n".join(
    f"{c.capitalize()} & {100 * pcl[c]['precision']:.1f}\\% & {100 * pcl[c]['recall']:.1f}\\% & {100 * pcl[c]['f1-score']:.1f}\\% & "
    f"{int(pcl[c]['support'])} \\\\" for c in ("new", "mid", "old"))
sub["P1_DAY_ROWS"] = "\n".join(
    f"Day {d.split('_')[1]} & {v['expected_class'].capitalize()} & {v['count']} & {100 * v['accuracy']:.1f}\\% \\\\"
    for d, v in ext["p1_conv"]["per_day"].items())
PM = {"convnext_tiny_224": "ConvNeXt-Tiny", "convnext_tiny_384": "ConvNeXt-Tiny-384",
      "efficientnet_b3_300": "EfficientNet-B3"}
sub["P1_MODEL_ROWS"] = "\n".join(
    f"{PM[m]} & {v['size']}$\\times${v['size']} & {v['bs']} & {v['epochs']} & {v['best_epoch']} & {v['acc']:.2f}\\% \\\\"
    for m, v in ext["p1_models"].items())
hp = ext["p1_hyper"]
sub["P1_HYPER_ROWS"] = "\n".join([
    f"Batch size & {hp['batch_size']} \\\\", f"Maximum epochs & {hp['max_epochs']} \\\\", f"Learning rate & {hp['lr']:g} \\\\",
    f"Weight decay & {hp['weight_decay']:g} \\\\", f"Label smoothing & {hp['label_smoothing']:g} \\\\",
    f"Warm-up epochs & {hp['warmup_epochs']} \\\\", f"Epochs with frozen backbone & {hp['freeze_epochs']} \\\\",
    f"Early-stopping patience & {hp['patience']} epochs \\\\",
    f"Mixup / CutMix strength ($\\alpha$) & {hp['mixup_alpha']:g} / {hp['cutmix_alpha']:g} \\\\",
    f"Probability of applying Mixup or CutMix & {hp['mixup_prob']:g} \\\\"])
g = ext["p1_glcm"]
sub["P1_GLCM_ROWS"] = "\n".join([
    f"GLCM features only & Random forest & {100 * g['glcm_only']['random_forest']['accuracy']:.2f}\\% \\\\",
    f"GLCM features only & Support vector machine & {100 * g['glcm_only']['svm']['accuracy']:.2f}\\% \\\\",
    f"GLCM features only & XGBoost & {100 * g['glcm_only']['xgboost']['accuracy']:.2f}\\% \\\\"])
rnd = ext["p1_random"]
sub["P1_RANDOM_ROWS"] = "\n".join(
    f"{k + 1} & {r['zoom']} & {r['lighting'].replace('light', 'bright').capitalize()} & {r['true_class'].capitalize()} & "
    f"{r['pred_class'].capitalize()} & {100 * r['confidence']:.1f}\\% & {'Yes' if r['correct'] else 'No'} \\\\"
    for k, r in enumerate(rnd))
sub["P1_RANDOM_OK"] = str(sum(r["correct"] for r in rnd))
sub["P1_RANDOM_N"] = str(len(rnd))
mj = ext["metrics"]["jockey"]
sub["J_ERR_LOW"] = f"{sum(mj[z]['fp'] + mj[z]['fn'] for z in ('3x', '6x')):,}"
sub["J_ERR_ALL"] = f"{mj['all']['fp'] + mj['all']['fn']:,}"
import pandas as pd  # noqa: E402
RES = HERE.parents[1] / "results"
for b, key in (("adidas", "A_MID_FRAC"), ("jockey", "J_MID_FRAC")):
    pp = pd.concat([pd.read_csv(RES / b / f"consensus_lopo_{d}.csv", usecols=["p"])
                    for d in ("raghav_to_shashwat", "shashwat_to_raghav")]).p
    sub[key] = f"{100 * ((pp >= 0.3) & (pp <= 0.7)).mean():.0f}\\%"
cnt = ext["counts"]
sub["J_UNIQUE"] = f"{sum(cnt[f'jockey_{z}']['real'] + cnt[f'jockey_{z}']['fake'] for z in ZO['jockey']):,}"


def main():
    tex = TEX
    for k, v in sub.items():
        tex = tex.replace(f"<<{k}>>", v)
    assert "<<" not in tex, [l for l in tex.splitlines() if "<<" in l][:5]
    work = HERE / "build"
    work.mkdir(exist_ok=True)
    (work / "assets").mkdir(exist_ok=True)
    for f in A.iterdir():
        if f.suffix in (".png", ".jpg", ".jpeg"):
            shutil.copy(f, work / "assets" / f.name)
    (work / f"{NAME}.tex").write_text(tex, encoding="utf-8")
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{NAME}.tex"], cwd=work,
                           capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    shutil.copy(work / f"{NAME}.pdf", OUT / f"{NAME}.pdf")
    import pymupdf  # headings for the Word post-processing (fix_docx.ps1)
    toc = pymupdf.open(work / f"{NAME}.pdf").get_toc()
    first = next(i for i, t in enumerate(toc) if t[0] == 1 and t[1].startswith("Introduction"))
    body = [{"l": l, "t": t} for l, t, _ in toc[first:] if t != "Bibliography"]
    (work / "toc.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    warn = [l for l in r.stdout.splitlines() if "undefined" in l.lower() or "Overfull \\hbox" in l]
    print("compiled;", len(warn), "warnings of interest")
    for w in warn[:15]:
        print("  ", w)


if __name__ == "__main__":
    main()
