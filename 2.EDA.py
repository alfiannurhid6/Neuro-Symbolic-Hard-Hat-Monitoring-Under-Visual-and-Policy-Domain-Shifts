import cv2 
import os 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams['font.size'] = 15

if __name__ == "__main__": 
    verbose = True 
    data_path = os.path.join(os.getcwd(), 'test')

    source_data_path = os.path.join(data_path,'images')
    target_data_path = os.path.join(data_path,'images_shift_light')
    ### Also label the domain 0 (Source) and 1 (Target)
    source_data_ls= [0] + os.listdir(source_data_path)
    target_data_ls= [1] + os.listdir(target_data_path)

    if verbose: 
        sample_num= 14 
        source_img = cv2.imread(os.path.join(source_data_path,source_data_ls[1:][sample_num]))
        target_img = cv2.imread(os.path.join(target_data_path,target_data_ls[1:][sample_num]))

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Source")
        axes[0].axis("off")
        axes[1].imshow(cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB))
        axes[1].set_title("Target")
        axes[1].axis("off")
        plt.tight_layout()
        plt.show()

    features = []
    labels = []

    for domain_data in (source_data_ls, target_data_ls):
        domain_label = domain_data[0]
        if domain_label == 0: 
            domain_path = source_data_path
        elif domain_label == 1: 
            domain_path = target_data_path
        for img_name in domain_data[1:]:
            img = cv2.imread(os.path.join(domain_path,img_name))
            img = cv2.resize(img, (32,32), interpolation= cv2.INTER_AREA)
            features.append(img.astype(np.float32).ravel()/ 255.0)
            labels.append(domain_label)
    
    ### Do a PCA and T-sne domain visualization 
    x = np.stack(features)
    labels = np.array(labels)

    pca = PCA(n_components=0.90,random_state=42)
    reduced_x = pca.fit_transform(x)
    points = TSNE(n_components=2,init="pca",learning_rate="auto",random_state=42,).fit_transform(reduced_x)
    
    fig, ax = plt.subplots()

    for domain_label, domain_name, color in [(0, "Source", "darkblue"),(1, "Target", "darkred"),]:
        mask = labels == domain_label
        ax.scatter(points[mask, 0], points[mask, 1],s=19, label=domain_name, color=color,)
    plt.title('Night')
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    fig.tight_layout()
    plt.show()