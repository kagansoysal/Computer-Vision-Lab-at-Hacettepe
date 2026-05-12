#!/usr/bin/env python
# coding: utf-8

# In[43]:


import os
import copy
import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import Subset, DataLoader, Dataset
from torch.utils.data import Subset
from collections import defaultdict
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm


# In[44]:


def train_model(model, bs, opt):
    print(f"Using device: {device}\n")

    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=8, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)

    optimizer = opt
    best_acc = 0.0
    best_model_state = None

    train_losses = []
    val_losses   = []
    val_accs     = []

    model.eval()
    dummy_input = torch.randn(1, 3, 128, 128).to(device)
    with torch.no_grad():
        model(dummy_input)
    print("GPU warmed up!\n")

    for epoch in range(1, 51):
        t0 = time.time()

        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss_total = 0.0
        correct = 0
        total   = 0
        with torch.no_grad():
            for val_inputs, val_labels in val_loader:
                val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
                val_outputs = model(val_inputs)
                val_loss   = loss_func(val_outputs, val_labels)
                val_loss_total += val_loss.item()
                _, preds = torch.max(val_outputs, 1)
                total   += val_labels.size(0)
                correct += (preds == val_labels).sum().item()

        val_loss     = val_loss_total / len(val_loader)
        val_accuracy = 100. * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_accuracy)

        epoch_time = time.time() - t0
        print(f" Epoch {epoch}/50 — "
              f"Train L: {train_loss:.4f}  Val L: {val_loss:.4f}  Val Acc: {val_accuracy:.2f}%  "
              f"({epoch_time:.1f}s)")

        if val_accuracy > best_acc:
            best_acc = val_accuracy
            best_model_state = copy.deepcopy(model.state_dict())

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return best_acc, model, train_losses, val_losses, val_accs


# In[45]:


def test_model(model):
  test_loader   = DataLoader(test_dataset,   batch_size=32, shuffle=False,
                            num_workers=2, pin_memory=True)

  true_prediction = 0
  total = 0

  all_preds = []
  all_labels = []

  with torch.no_grad():
      for inputs, labels in test_loader:
          inputs, labels = inputs.to(device), labels.to(device)
          outputs = model(inputs)
          _, predicted_target = torch.max(outputs.data, 1)
          total += labels.size(0)
          true_prediction += (predicted_target == labels).sum().item()

          all_preds.extend(predicted_target.cpu().numpy())
          all_labels.extend(labels.cpu().numpy())

  print(f"Accuracy: {100 * true_prediction / total}%")

  return all_labels, all_preds


# In[46]:


def compare_bs_and_lr(results):
  fig, axs = plt.subplots(3, 1, figsize=(12, 15))
  axs[0].set_title("Train Loss vs Epochs")
  axs[1].set_title("Validation Loss vs Epochs")
  axs[2].set_title("Validation Accuracy vs Epochs")

  for (batch_size, lr), metrics in results.items():
      label = f"BS={batch_size}, LR={lr}"
      axs[0].plot(metrics['train_loss'], label=label)
      axs[1].plot(metrics['val_loss'], label=label)
      axs[2].plot(metrics['val_accuracy'], label=label)

  for ax in axs:
      ax.set_xlabel("Epoch")
      ax.set_ylabel("Value")
      ax.legend()
      ax.grid(True)

  plt.tight_layout()
  plt.show()


# In[47]:


def draw_conf_matrix(all_labels, all_preds):
  conf_matrix = confusion_matrix(all_labels, all_preds)

  plt.figure(figsize=(10, 8))
  sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["apple_pie", "cheesecake", "chicken_curry", "french_fries", "fried_rice", "hamburger", "hot_dog", "ice_cream", "omelette", "pizza", "sushi"]
                                                            , yticklabels=["apple_pie", "cheesecake", "chicken_curry", "french_fries", "fried_rice", "hamburger", "hot_dog", "ice_cream", "omelette", "pizza", "sushi"])
  plt.ylabel('Real Labels')
  plt.xlabel('Predicted')
  plt.title('Confusion Matrix')
  plt.show()


# In[48]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# In[49]:


from google.colab import drive
drive.mount('/content/drive')


# In[91]:


train_transform = transforms.Compose([
    transforms.RandomResizedCrop((128, 128), scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])


val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

data_root = "/content/drive/MyDrive/food11"

train_dataset = datasets.ImageFolder(f"{data_root}/train", transform=train_transform)
val_dataset = datasets.ImageFolder(f"{data_root}/validation", transform=val_transform)
test_dataset = datasets.ImageFolder(f"{data_root}/test", transform=val_transform)


# In[51]:


loss_func = nn.CrossEntropyLoss()
batch_sizes=[32, 64]
learning_rates=[0.001, 0.0005, 0.0001]


# In[52]:


class CNNNoRes(nn.Module):
    def __init__(self, dropout = 0.0):
        super(CNNNoRes, self).__init__()

        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, 11)

    def forward(self, X):
        X = self.pool(F.relu(self.bn1(self.conv1(X))))
        X = self.pool(F.relu(self.bn2(self.conv2(X))))
        X = self.pool(F.relu(self.bn3(self.conv3(X))))
        X = self.pool(F.relu(self.bn4(self.conv4(X))))
        X = self.pool(F.relu(self.bn5(self.conv5(X))))

        X = X.view(-1, 256 * 4 * 4)

        X = F.relu(self.fc1(X))
        X = self.dropout(X)
        X = self.fc2(X)

        return X


# In[53]:


results_of_noRes = {}
best_val_acc = 0
best_cfg_noRes = None
best_model = None

for batch_size in batch_sizes:
    for lr in learning_rates:
        print(f"Training with batch_size={batch_size}, learning_rate={lr}")

        model = CNNNoRes().to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        val_accuracy, cand_model, train_losses, val_losses, val_accs = train_model(model, batch_size, optimizer)

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_cfg_noRes = (batch_size, lr)
            best_model = cand_model

        results_of_noRes[(batch_size, lr)] = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'val_accuracy': val_accs
        }
        print()


# In[54]:


compare_bs_and_lr(results_of_noRes)


# In[55]:


best_model_noRes = best_model
best_model_noRes.eval()


# In[56]:


all_labels_noRes, all_preds_noRes = test_model(best_model_noRes)


# In[57]:


draw_conf_matrix(all_labels_noRes, all_preds_noRes)


# In[60]:


best_model_noRes_dropout_03 = CNNNoRes(dropout = 0.3).to(device)
optimizer_noRes_dropout = optim.Adam(best_model_noRes_dropout_03.parameters(), lr=best_cfg_noRes[1])


# In[61]:


val_accuracy, model, train_losses, val_losses, val_accs = train_model(best_model_noRes_dropout_03, best_cfg_noRes[0], optimizer_noRes_dropout)


# In[62]:


best_model_noRes_dropout_03.eval()
all_labels_noRes_drop, all_preds_noRes_drop = test_model(best_model_noRes_dropout_03)


# In[63]:


draw_conf_matrix(all_labels_noRes_drop, all_preds_noRes_drop)


# In[64]:


best_model_noRes_dropout_05 = CNNNoRes(dropout = 0.5).to(device)
optimizer_noRes_dropout = optim.Adam(best_model_noRes_dropout_05.parameters(), lr=best_cfg_noRes[1])


# In[65]:


val_accuracy, model, train_losses, val_losses, val_accs = train_model(best_model_noRes_dropout_05, best_cfg_noRes[0], optimizer_noRes_dropout)


# In[66]:


best_model_noRes_dropout_05.eval()
all_labels_noRes_drop, all_preds_noRes_drop = test_model(best_model_noRes_dropout_05)


# In[67]:


draw_conf_matrix(all_labels_noRes_drop, all_preds_noRes_drop)


# In[69]:


class CNNWithRes(nn.Module):
    def __init__(self, dropout = 0.0):
        super(CNNWithRes, self).__init__()

        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.res1 = nn.Conv2d(32, 64, kernel_size=1, stride=2)

        self.conv5 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(512 * 4 * 4, 512)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, 11)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        identity = self.res1(x)

        out = F.relu(self.bn3(self.conv3(x)))

        out = self.pool(F.relu(self.bn4(self.conv4(out))))

        x = out + identity

        x = self.pool(F.relu(self.bn5(self.conv5(x))))

        x = x.view(-1, 512 * 4 * 4)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# In[70]:


results_of_withRes = {}
best_val_acc = 0
best_cfg_withRes     = None
best_state_withRes   = None

for batch_size in batch_sizes:
  for lr in learning_rates:
    print(f"Training with batch_size={batch_size}, learning_rate={lr}")

    model = CNNWithRes().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    val_accuracy, model_state, train_losses, val_losses, val_accs = train_model(model, batch_size, optimizer)

    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        best_cfg_withRes     = (batch_size, lr)
        best_state_withRes   = model_state

    results_of_withRes[(batch_size, lr)] = {
        'train_loss': train_losses,
        'val_loss':   val_losses,
        'val_accuracy': val_accs
    }
    print()


# In[71]:


compare_bs_and_lr(results_of_withRes)


# In[73]:


best_model_withRes = best_state_withRes
best_model_withRes.eval()


# In[74]:


all_labels_withRes, all_preds_withRes = test_model(best_model_withRes)


# In[75]:


draw_conf_matrix(all_labels_withRes, all_preds_withRes)


# In[76]:


best_model_withRes_dropout_03 = CNNWithRes(dropout = 0.3).to(device)
optimizer_withRes_dropout = optim.Adam(best_model_withRes_dropout_03.parameters(), lr=best_cfg_withRes[1])


# In[77]:


val_accuracy, model, train_losses, val_losses, val_accs = train_model(best_model_withRes_dropout_03, best_cfg_withRes[0], optimizer_withRes_dropout)


# In[78]:


best_model_withRes_dropout_03.eval()
all_labels_withRes_drop, all_preds_withRes_drop = test_model(best_model_withRes_dropout_03)


# In[79]:


draw_conf_matrix(all_labels_withRes_drop, all_preds_withRes_drop)


# In[80]:


best_model_withRes_dropout_05 = CNNWithRes(dropout = 0.5).to(device)
optimizer_withRes_dropout = optim.Adam(best_model_withRes_dropout_05.parameters(), lr=best_cfg_withRes[1])


# In[81]:


val_accuracy, model, train_losses, val_losses, val_accs = train_model(best_model_withRes_dropout_05, best_cfg_withRes[0], optimizer_withRes_dropout)


# In[82]:


best_model_withRes_dropout_05.eval()
all_labels_withRes_drop, all_preds_withRes_drop = test_model(best_model_withRes_dropout_05)


# In[83]:


draw_conf_matrix(all_labels_withRes_drop, all_preds_withRes_drop)


# In[97]:


import torchvision.models as models

mobile_net_1 = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

for param in mobile_net_1.parameters():
    param.requires_grad = False

mobile_net_1.classifier[1] = nn.Linear(mobile_net_1.last_channel, 11)

for param in mobile_net_1.classifier[1].parameters():
    param.requires_grad = True


# In[98]:


optimizer = optim.Adam(mobile_net_1.classifier[1].parameters(), lr=0.0001)
mobile_net_1 = mobile_net_1.to(device)
val_accuracy, model, train_losses, val_losses, val_accs = train_model(mobile_net_1, 64, optimizer)


# In[99]:


all_labels_mobNet_1, all_preds_mobNet1 = test_model(mobile_net_1)


# In[100]:


draw_conf_matrix(all_labels_mobNet_1, all_preds_mobNet1)


# In[101]:


mobile_net_2 = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

for param in mobile_net_2.parameters():
    param.requires_grad = False

for idx in (-2, -1):
    for param in mobile_net_2.features[idx].parameters():
        param.requires_grad = True

in_features = mobile_net_2.classifier[1].in_features
mobile_net_2.classifier[1] = nn.Linear(in_features, 11)

for param in mobile_net_2.classifier[1].parameters():
    param.requires_grad = True


# In[102]:


optimizer = optim.Adam(mobile_net_2.classifier[1].parameters(), lr=0.001)

mobile_net_2 = mobile_net_2.to(device)
val_accuracy, model, train_losses, val_losses, val_accs = train_model(mobile_net_2, 64, optimizer)


# In[103]:


all_labels_mobNet_2, all_preds_mobNet2 = test_model(mobile_net_2)


# In[104]:


draw_conf_matrix(all_labels_mobNet_2, all_preds_mobNet2)

