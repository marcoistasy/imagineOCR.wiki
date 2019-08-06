imagineOCR is a trainable OCR, and so there are a several steps that must be taken in order for it to function properly. Below we'll deal with these steps, in broad strokes, one-by-one. 

## Image Annotation
This is the first step in training an object detection algorithm. While we recommend [LabelImg](https://github.com/tzutalin/labelImg), any computer vision annotation tool will suffice. In this step, there is no use worrying about image processing, as the `.xml` files generated will work for any permutation of the image.

### Generation of `TFRecord`
The `.xml` files in the previous step are rather universal, and we need to transmute them into a format that Tensorflow understands. To do this, we will use the `xml_to_csv.py` script to create `.csv` files from the `.xml`; following, we'll use the `generate_tfrecord.py` script to further 