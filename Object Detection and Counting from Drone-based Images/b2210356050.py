#!/usr/bin/env python
# coding: utf-8

# # BBM418 - Computer Vision Laboratory
# ### Assignment 3 - Object Detection and Car Counting from Drone-based Images
# 
# **Name:**  Gazi Kağan Soysal
# 
# **Student ID:**  2210356050
# 
# ---
# 
# ### Description
# The aim of this project is to find the total number of cars in aerial photographs. For this, the YOLOv8n model will be used. Performance comparisons will be made for YOLOv8n models with different parameters and analyses will be presented.
# 

# ### Installing the necessary libraries and packages and providing connections for the dataset

# In[2]:


get_ipython().system('pip install ultralytics')


# In[3]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# In[4]:


from google.colab import drive
drive.mount('/content/drive')


# ### Converting dataset to YOLO compatible format

# In[ ]:


def convert_annotations_to_yolo(split='train'):
    image_dir = Path(f'cars_dataset/Images')
    annot_dir = Path(f'cars_dataset/Annotations')
    image_list_path = Path(f'cars_dataset/ImageSets/{split}.txt')

    output_image_dir = Path(f'yolo_data/images/{split}')
    output_label_dir = Path(f'yolo_data/labels/{split}')
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    with open(image_list_path, 'r') as f:
        image_ids = [line.strip() for line in f.readlines()]

    for image_id in image_ids:
        img_path = image_dir / f'{image_id}.png'
        annot_path = annot_dir / f'{image_id}.txt'

        with Image.open(img_path) as img:
            w, h = img.size
            img_copy = img.copy()

        img_copy.save(output_image_dir / f'{image_id}.jpg')

        yolo_lines = []
        with open(annot_path, 'r') as af:
            for line in af:
                x1, y1, x2, y2, count = map(int, line.strip().split())
                xc = ((x1 + x2) / 2) / w
                yc = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        with open(output_label_dir / f'{image_id}.txt', 'w') as out_f:
            out_f.write('\n'.join(yolo_lines))

for split in ['train', 'val', 'test']:
    convert_annotations_to_yolo(split)


# - This method uses the images we have, annotation files, and information in the ImageSets folder to create a folder structure that YOLO can use.

# ### Training Models

# **What Does the freeze Parameter Do?**
# 
# The freeze parameter specifies how many layers of the pre-trained YOLOv8 model should be frozen (excluded from training). The earlier layers of the model (the backbone) typically learn general features such as edges, textures, and basic shapes. Freezing these layers can reduce training time, prevent overfitting, maintain already learned universal features.
# 
# **Architecture Breakdown**
# 
# The YOLOv8 model typically consists of the following components:
# 
# **Backbone:** Extracts general features from the input image (e.g., Conv, C2f, SPPF)
# 
# **Neck:** Fuses features from different scales (similar to FPN)
# 
# **Head:** Outputs class probabilities and bounding box coordinates
# 
# ---
# 
# **freeze=0:**	    No layers frozen | entire model is trainable
# 
# **freeze=5:**	    Initial backbone | The first 5 layers (Conv + C2f blocks) are frozen. These capture low-level features.
# 
# **freeze=10:**	Larger backbone area | More of the backbone is frozen, limiting updates to higher-level layers
# 
# **freeze=21:**	    Backbone + neck	| Only the head is trained, suitable for lightweight fine-tuning
# 
# - Layers are frozen using model.model[:freeze] which disables gradient updates for the selected layers.
# 
# 
# 
# 
# 
# 
# **Hyperparameter Variations Each freeze configuration was trained using the following combinations of hyperparameters:**
# 
# | Trial | Learning Rate | Batch Size | Optimizer |
# |-------|----------------|------------|-----------|
# | 1     | 0.001          | 32         | SGD       |
# | 2     | 0.0001         | 64         | Adam      |
# 
# 
# **Learning Rate (lr0):** Controls how fast the model updates. Larger values may speed up training but can overshoot. Smaller values are more stable but slower.
# 
# **Batch Size:** Affects memory usage and training dynamics. Larger batches are more stable but require more memory.
# 
# **Optimizer:** SGD (Stochastic Gradient Descent), offers controlled and interpretable updates. Adam (Adaptive optimizer), faster convergence with momentum and learning rate adaptation.
# 
# Additional Training Settings
# The following settings were also used during training:
# 
# **cos_lr=True:** Enables Cosine Learning Rate Scheduling, gradually reducing the learning rate over time.
# 
# **weight_decay=0.01:** Applies L2 regularization to prevent overfitting.
# 
# **device='cuda':** Model training was executed on GPU.
# 
# This setup allows a comparative analysis between fully trainable and partially frozen versions of the YOLOv8 model to observe how freezing affects performance, training stability, and generalization.

# In[5]:


freeze_nums = [0, 5, 10, 21]
learning_rates = [0.001, 0.0001]
batch_sizes = [32, 64]
optimizers = ['SGD', 'Adam']


# In[6]:


for freeze_num in freeze_nums:
  for exp_num in range(2):
    lr = learning_rates[exp_num]
    bs = batch_sizes[exp_num]
    optim = optimizers[exp_num]

    print(f"Training: freeze={freeze_num}, lr={lr}, bs={bs}, optim={optim}")
    model = YOLO('yolov8n.pt')

    model.train(
        verbose=False,
        data='/content/drive/MyDrive/datasets/yolo_data/cars_dataset.yaml',
        epochs=50,
        imgsz=640,
        lr0=lr,
        batch=bs,
        optimizer = optim,
        project='car_detector',
        name='yolov8n_freeze:' + str(freeze_num) + '_lr:' + str(lr) + '_bs:' + str(bs) + '_optim:' + optim,
        freeze=freeze_num,
        weight_decay=0.01,
        cos_lr=True,
        device='cuda'
    )


# - By looking at the training output, values ​​for each epoch of each model can be examined.

# ### Exact Match Accuracy (EMA) and Mean Square Error (MSE)

# In[11]:


for freeze_num in freeze_nums:
  for exp_num in range(2):
      lr = learning_rates[exp_num]
      bs = batch_sizes[exp_num]
      optim = optimizers[exp_num]

      model_name = f'yolov8n_freeze:{freeze_num}_lr:{lr}_bs:{bs}_optim:{optim}'
      print(model_name)

      model = YOLO(f'/content/car_detector/{model_name}/weights/best.pt')

      base_path = '/content/drive/MyDrive/datasets/yolo_data'
      images_dir = os.path.join(base_path, 'images/test')
      labels_dir = os.path.join(base_path, 'labels/test')

      image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg') or f.endswith('.png')]
      image_files.sort()

      exact_matches = 0
      total_images = len(image_files)
      mse_errors = []

      for image_file in image_files:
          image_path = os.path.join(images_dir, image_file)
          label_path = os.path.join(labels_dir, image_file.replace('.jpg', '.txt').replace('.png', '.txt'))

          if os.path.exists(label_path):
              with open(label_path, 'r') as f:
                  gt_count = len(f.readlines())
          else:
              gt_count = 0

          result = model(image_path, verbose=False)[0]
          pred_count = len(result.boxes)

          if pred_count == gt_count:
              exact_matches += 1

          mse_errors.append((pred_count - gt_count) ** 2)

      exact_match_accuracy = (exact_matches / total_images) * 100
      mse = np.mean(mse_errors)

      print(f'📊 Exact Match Accuracy: {exact_match_accuracy:.2f}%')
      print(f'📉 Mean Squared Error (MSE): {mse:.4f}')
      print()


# ####  *Exact Match Accuracy*
# This metric calculates the percentage of test images for which the model predicts **exactly the same number of cars** as the ground truth annotations.  
# It is a strict measure that only counts predictions as correct if the object count is **perfectly matched**.
# 
# - **High Exact Match Accuracy** indicates that the model is reliable in estimating the number of cars in an image.
# 
# ####  *Mean Squared Error (MSE)*
# This metric computes the **average of the squared differences** between the predicted number of cars and the actual number of cars across all test images.
# 
# - **Lower MSE** means that the model's predicted car counts are generally closer to the ground truth, even if not exactly equal.
# - Unlike Exact Match Accuracy, MSE allows for partial correctness and penalizes larger deviations more heavily.
# 
# Both metrics together give a comprehensive view of the model's **object counting performance**.
# 

# **Observations:**
# 
# - Models with `freeze=0` generally perform the best in both Exact Match Accuracy and MSE, showing the advantage of using the full feature extraction capability of the pretrained YOLOv8n backbone.
# - When `freeze=21` (i.e., all layers frozen), the performance degrades significantly. This suggests that the model is not able to adapt to the dataset when feature extraction is completely disabled.
# - Learning rate and optimizer choices also have a clear impact. In most freeze settings, `SGD` with a higher learning rate (0.001) leads to better Exact Match Accuracy compared to `Adam` with a lower learning rate (0.0001).
# - However, MSE values indicate that while the count is often close to the true value, it is not necessarily exact—especially as more layers are frozen.
# - Best overall performance is observed for the configuration: `freeze=0`, `lr=0.0001`, `bs=64`, `Adam`, with the highest Exact Match Accuracy of 30.00% and lowest MSE of 16.3250.
# 
# These results demonstrate the importance of fine-tuning the backbone and choosing suitable hyperparameters for accurate object counting in YOLOv8.

# ### Example of Model Prediction with IoU (Intersection over Union)
# 
# This section presents a visual comparison between the ground truth bounding boxes and the predicted bounding boxes generated by the trained model. The predictions are ealuated using **IoU (Intersection over Union)**, a metric that measures the overlap between the predicted and actual bounding boxes. Higher IoU values indicate better alignment between predictions and ground truth.

# In[12]:


image_name = '20160331_NTU_00058.jpg'
image_path = f'/content/drive/MyDrive/datasets/yolo_data/images/test/{image_name}'
label_path = f'/content/drive/MyDrive/datasets/yolo_data/labels/test/{image_name.replace(".jpg", ".txt")}'
img_size = 640

img_gt = cv2.imread(image_path)
img_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)
h, w, _ = img_gt.shape

if os.path.exists(label_path):
    with open(label_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            class_id, x_center, y_center, width, height = map(float, line.strip().split())
            x1 = int((x_center - width / 2) * w)
            y1 = int((y_center - height / 2) * h)
            x2 = int((x_center + width / 2) * w)
            y2 = int((y_center + height / 2) * h)

            cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 255, 0), 2)

results = model(image_path, verbose=False)
img_pred = results[0].plot()
img_pred = cv2.cvtColor(img_pred, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(16, 8))

plt.subplot(1, 2, 1)
plt.imshow(img_gt)
plt.title("Ground Truth")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img_pred)
plt.title("Model Prediction")
plt.axis('off')

plt.tight_layout()
plt.show()


# ### IoU-Based Visual Evaluation of Model Predictions
# 
# In this section, each trained model is evaluated on a selected test image using **IoU (Intersection over Union)** to visualize and analyze detection accuracy.
# 
# The process is as follows:
# 
# - The ground truth bounding boxes are loaded from the corresponding `.txt` label file and converted from YOLO format to pixel coordinates.
# - The model is used to generate predicted bounding boxes for the same image.
# - For each predicted box, IoU is computed against all ground truth boxes.
# - A prediction is considered a **true positive (TP)** if its IoU with an unmatched ground truth box is greater than or equal to a predefined threshold (set to 0.7 in this case).
# - Each predicted box is drawn in:
#   - **Green** if it is a true positive (correctly detected car),
#   - **Blue** if it is a false positive (incorrect detection),
#   - **Red** if it is a ground truth box that was not matched by any prediction (false negative).
# - The resulting image provides a clear visual comparison between predicted and actual bounding boxes for each model.
# 
# This visualization helps to qualitatively understand how well the model detects objects in terms of both **localization accuracy** and **detection coverage**.

# In[13]:


def compute_iou(box1, box2):
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area != 0 else 0


image_name = '20160331_NTU_00058.jpg'
image_path = f'/content/drive/MyDrive/datasets/yolo_data/images/test/{image_name}'
label_path = f'/content/drive/MyDrive/datasets/yolo_data/labels/test/{image_name.replace(".jpg", ".txt")}'
iou_threshold = 0.7


for freeze_num in freeze_nums:
  for exp_num in range(2):
      lr = learning_rates[exp_num]
      bs = batch_sizes[exp_num]
      optim = optimizers[exp_num]

      model_name = f'yolov8n_freeze:{freeze_num}_lr:{lr}_bs:{bs}_optim:{optim}'
      model_path = f'/content/car_detector/{model_name}/weights/best.pt'

      model = YOLO(model_path)

      img = cv2.imread(image_path)
      img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
      img_copy = img.copy()
      h, w, _ = img.shape

      gt_boxes = []
      with open(label_path, 'r') as f:
          for line in f:
              cls, xc, yc, bw, bh = map(float, line.strip().split())
              x1 = int((xc - bw / 2) * w)
              y1 = int((yc - bh / 2) * h)
              x2 = int((xc + bw / 2) * w)
              y2 = int((yc + bh / 2) * h)
              gt_boxes.append([x1, y1, x2, y2])

      results = model(image_path, verbose=False)
      preds = results[0].boxes
      pred_boxes = preds.xyxy.cpu().numpy()

      matched_gt = [False] * len(gt_boxes)

      for pred_box in pred_boxes:
          x1, y1, x2, y2 = map(int, pred_box[:4])
          color = (255, 0, 0)
          for j, gt in enumerate(gt_boxes):
              iou = compute_iou([x1, y1, x2, y2], gt)
              if iou >= iou_threshold and not matched_gt[j]:
                  matched_gt[j] = True
                  color = (0, 255, 0)
                  break
          cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)

      for i, matched in enumerate(matched_gt):
          if not matched:
              x1, y1, x2, y2 = gt_boxes[i]
              cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 1)

      plt.figure(figsize=(8, 6))
      plt.imshow(img_copy)
      plt.title(f"{model_name} - Prediction on {image_name}\nGreen: TP, Red: FP, Blue: FN")
      plt.axis('off')
      plt.show()


# - When examining the example image, the performance differences between the models become clearly apparent. Based on the Exact Match Accuracy (EMA) and Mean Squared Error (MSE) values, the model with `freeze=0` demonstrates the best performance, while the model with `freeze=21` performs the worst. Especially in cases where vehicles are partially occluded by objects like trees, `freeze=0` can still successfully detect the cars, whereas `freeze=21` often fails to do so.
# 
# - Additionally, even for clearly visible vehicles, the model with `freeze=21` struggles to accurately align with the cars, sometimes detecting only parts of them or missing them altogether. In contrast, `freeze=0` shows significantly better localization accuracy and makes almost no mistakes in such scenarios.

# ### Loss Plots

# In[14]:


for freeze_num in freeze_nums:
  for exp_num in range(2):
      lr = learning_rates[exp_num]
      bs = batch_sizes[exp_num]
      optim = optimizers[exp_num]

      model_name = f'yolov8n_freeze:{freeze_num}_lr:{lr}_bs:{bs}_optim:{optim}'
      img_path = f'/content/car_detector/{model_name}/results.png'

      try:
          img = Image.open(img_path)
          plt.figure(figsize=(8, 5))
          plt.imshow(img)
          plt.axis('off')
          plt.title(f"Training Metrics - {model_name}")
          plt.show()
      except FileNotFoundError:
          print(f"[!] Grafik bulunamadı: {img_path}")


# - When analyzing the training loss graphs, it is observed that models with fewer frozen layers (i.e., models where more layers are trainable) tend to achieve lower loss values. This indicates that allowing the backbone to update during training helps the model learn more effectively. Additionally, the use of cosine learning rate scheduling gradually reduces the learning rate over time, encouraging the model to fine-tune its weights during later epochs. This effect is especially noticeable in models with higher freeze values, where the learning rate decay leads to a late but visible decrease in the loss curve.
# 
# - In general, the best loss values stabilize around 0.8. While this is a reasonable result, further improvements are possible. Reducing the loss even more could bring the model closer to optimal performance. One effective approach could be to increase the number of training epochs, which would allow the model to continue refining its predictions and potentially converge to a lower loss value.
# 

# ### Calculating Metrics
# 
# In order to evaluate the performance of object detection models, several standard metrics are used:
# 
# - **Precision (mean)**:  
#   Precision measures the proportion of correctly predicted positive samples (True Positives) out of all predicted positive samples (True Positives + False Positives).  
#   $$ \text{Precision} = \frac{TP}{TP + FP} $$  
#   A high precision score indicates that the model makes few false positive predictions.
# 
# - **Recall (mean)**:  
#   Recall measures the proportion of correctly predicted positive samples out of all actual positive samples (True Positives + False Negatives).  
#   $$ \text{Recall} = \frac{TP}{TP + FN} $$  
#   A high recall score means the model is successfully detecting most of the actual objects.
# 
# - **mAP@0.5 (Mean Average Precision at IoU=0.5)**:  
#   This is the average precision calculated at a fixed IoU threshold of 0.5. It evaluates how well the model localizes and classifies objects with a moderate overlap requirement.
# 
# - **mAP@0.5:0.95 (Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95)**:  
#   This metric is a more rigorous version of mAP that averages precision across multiple IoU thresholds (0.5 to 0.95 with 0.05 increments). It reflects both detection and localization accuracy in a more comprehensive way.
# 
# These metrics collectively provide a detailed understanding of model performance across various detection challenges such as accuracy, completeness, and localization quality.
# 

# In[15]:


results_dict = {}

for freeze_num in freeze_nums:
  for exp_num in range(2):
      lr = learning_rates[exp_num]
      bs = batch_sizes[exp_num]
      optim = optimizers[exp_num]

      model_name = f'yolov8n_freeze:{freeze_num}_lr:{lr}_bs:{bs}_optim:{optim}'
      print("Test with " + model_name)
      print()

      model = YOLO(f'/content/car_detector/{model_name}/weights/best.pt')

      metrics = model.val(
          data='/content/drive/MyDrive/datasets/yolo_data/cars_dataset.yaml',
          split='test'
      )

      results_dict[model_name] = {
          'precision': metrics.box.mp,
          'recall': metrics.box.mr,
          'map50': metrics.box.map50,
          'map50_95': metrics.box.map
      }


# In[16]:


for model_name, metrics in results_dict.items():
    print(f"Model: {model_name}")
    print(f"  Precision (mean): {metrics['precision']:.4f}")
    print(f"  Recall (mean): {metrics['recall']:.4f}")
    print(f"  mAP@0.5: {metrics['map50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['map50_95']:.4f}")
    print()


# ### Evaluation of Validation Metrics (Precision, Recall, mAP@0.5, mAP@0.5:0.95)
# 
# The validation results indicate that **freezing fewer layers** leads to better performance across all evaluation metrics. Below is a summary of key insights:
# 
# - **Best Performing Models**:  
#   - The best overall performance is achieved by `yolov8n_freeze:0_lr:0.001_bs:32_optim:SGD`, with **Precision: 0.9890**, **Recall: 0.9704**, **mAP@0.5: 0.9918**, and **mAP@0.5:0.95: 0.8092**.  
#   - Very similar performance is observed with `yolov8n_freeze:0_lr:0.0001_bs:64_optim:Adam`, showing that both SGD and Adam optimizers are effective when no layers are frozen.
# 
# - **Impact of Freezing Layers**:  
#   - As the number of frozen layers increases (from 0 → 21), all metrics **consistently degrade**. This is expected, as freezing more layers (especially in the backbone) limits the model's capacity to adapt to the dataset.
#   - Models with `freeze=21` perform significantly worse, especially in **Recall** and **mAP@0.5:0.95**, which suggests they are less capable of detecting all true positives and making precise localizations.
# 
# - **Effect of Optimizer and Learning Rate**:  
#   - While Adam performs comparably well at lower learning rates (0.0001), SGD with a higher learning rate (0.001) often results in slightly better mAP scores.
#   - This may be due to SGD's ability to generalize better with higher learning rates in scenarios with more trainable parameters.
# 
# - **Overall Trends**:
#   - **Precision** remains relatively high across all configurations, meaning the models tend to avoid false positives.
#   - **Recall** and **mAP@0.5:0.95** decrease more sharply with higher freeze values, indicating the model struggles to localize and detect all objects accurately when too many layers are frozen.
# 
# In conclusion, **the most effective models are those with no frozen layers**, allowing full fine-tuning of the pretrained weights. Freezing too many layers harms the model’s ability to generalize and adapt to the specific characteristics of the dataset.
# 

# ### Further Improvements
# 
# To further enhance the model's performance in object detection and counting, several strategies can be considered:
# 
# - **Increase Training Epochs**: Extending the number of epochs can help the model converge better, especially when learning rate scheduling is used.
# 
# - **Data Augmentation**: Applying more diverse augmentations (e.g., random rotation, brightness adjustment, blur) may improve generalization to different conditions like occlusions or lighting changes.
# 
# - **Hyperparameter Tuning**: More fine-grained tuning of parameters such as learning rate, batch size, weight decay, and momentum can improve the optimization process.
# 
# - **Post-processing Enhancements**: Fine-tuning the non-maximum suppression (NMS) threshold or integrating soft-NMS could reduce redundant detections and improve precision.
# 
# - **Balanced Dataset**: Ensuring a balanced and comprehensive dataset that includes different angles, occlusions, and lighting conditions can significantly boost robustness.
# 
# - **Model Ensemble**: Combining predictions from multiple trained models (ensemble methods) may provide more stable and accurate results.
# 

# ### Alternative Methods for Object Counting
# 
# In addition to object detection models like YOLO, several other approaches can be used to solve object counting problems:
# 
# - **Density Map Estimation**:  
#   Instead of detecting each object individually, a CNN-based model predicts a density map where each pixel represents the likelihood of an object. Summing the values of the map gives the total count. This is particularly effective in crowded scenes (e.g., people or car counting).
# 
# - **Regression-based Models**:  
#   These models directly regress to a count value from the input image without explicitly localizing objects. Although simple, they may lack interpretability and spatial precision.
# 
# - **Segmentation-based Methods**:  
#   Semantic or instance segmentation models (like Mask R-CNN) can be used to segment each object in an image and then count the number of segmented instances.
# 
# - **Transformer-based Models**:  
#   Vision Transformers (ViT) or DETR can handle complex relationships in the image and be fine-tuned for object detection and counting, often achieving competitive results on challenging datasets.
# 
# - **Classical Image Processing Techniques**:  
#   In some simple or constrained environments, edge detection, contour finding, or blob detection methods using OpenCV can also be used for object counting, although they are less robust to real-world variation.
# 
# Each of these approaches has its strengths and weaknesses and can be chosen based on the specific problem context, data characteristics, and required accuracy.
# 
