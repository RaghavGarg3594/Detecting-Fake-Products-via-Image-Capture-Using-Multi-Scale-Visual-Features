# Abstract

**Detecting Fake Products via Image Capture Using Multi-Scale Visual Features**
Raghav Garg (2310110697), Shashwat Rajan (2510111019) · Advisor: Sumit Shekhar · Panel 3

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
