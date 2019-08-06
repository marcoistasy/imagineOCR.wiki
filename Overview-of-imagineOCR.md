imagineOCR is a trainable OCR, and so there are a several steps that must be taken in order for it to function properly. Below we'll deal with these steps, in broad strokes, one-by-one. 

## Image Annotation
This is the first step in training an object detection algorithm. While we recommend [LabelImg](https://github.com/tzutalin/labelImg), any computer vision annotation tool will suffice. In this step, there is no use worrying about image processing, as the `.xml` files generated will work for any permutation of the image.

### Generation of `TFRecord`
The `.xml` files in the previous step are rather universal, and we need to transmute them into a format that Tensorflow understands. To do this, we will use the `xml_to_csv.py` script to create `.csv` files from the `.xml`. Following, we'll use the `generate_tfrecord.py` script to get the `.csv` files into a `.record`.

## Model Training
Here is where the magic happens. Using transfer-learning, we'll use a [pretrained model](https://github.com/marcoistasy/imagineOCR/wiki/Pretrained-Models) and retrain it on our dataset. At this stage, the model will use our generated `.record` to learn the features of the images, so any image preprocessing should be donw before running the `train.py` script.

#### Exporting Frozen Inference Graph
After training the model we'll need to export a `.pb` file (called a frozen inference graph) in order to feed it into the `object_detection.py`. This can be done via the `export_inference_graph.py` script.

## Image Segmentation
Empirically, we've found that the exported `.pb` file is unable to detect objects as small as a typed character in a large image, and so before running `object_detection.py`, we'll need a way to segment the image into processable chunks. While we use `text_detection.py` to generate the bounding boxes of text via the EAST neural network, any image segmentation script will do.

## Model Deployment
Having segmented our image, we can now run `object_detection.py` to detect each character in the segmented images.