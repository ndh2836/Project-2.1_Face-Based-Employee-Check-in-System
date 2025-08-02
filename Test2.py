import os
import faiss
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
import streamlit as st

# --- Cấu hình ---
DATASET_PATH = 'Dataset'
FACE_FEATURES_INDEX_FILE = 'facenet_features.index'
LABEL_MAP_FILE = 'facenet_label_map.npy'
VECTOR_DIM = 512
CHECKIN_THRESHOLD = 1.0  # Ngưỡng khoảng cách L2. Cần điều chỉnh.
IMAGE_SIZE = 300
MODEL_PRETRAINED = 'vggface2'

# --- Chuẩn bị dữ liệu và mô hình ---
st.set_page_config(page_title="Hệ thống điểm danh khuôn mặt", layout="wide")

@st.cache_resource
def load_model():
    """Tải mô hình InceptionResnetV1 đã được huấn luyện trước."""
    return InceptionResnetV1(pretrained=MODEL_PRETRAINED).eval()

face_recognition_model = load_model()

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def extract_feature(image_data, model):
    """Trích xuất vector đặc trưng từ ảnh bằng mô hình FaceNet."""
    try:
        img = Image.open(image_data).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            features = model(img_tensor)
        return features.squeeze().numpy().astype('float32')
    except Exception as e:
        st.error(f"Lỗi khi xử lý ảnh: {e}")
        return None

def extract_features_from_dataset(dataset_path, model):
    """Trích xuất tất cả đặc trưng từ dataset và lưu vào FAISS index."""
    if not os.path.exists(dataset_path):
        st.error(f"Thư mục dataset '{dataset_path}' không tồn tại. Vui lòng tải xuống và giải nén dataset.")
        return None, None

    image_paths = []
    labels = []
    for filename in os.listdir(dataset_path):
        if filename.endswith(('.jpg', '.JPG', '.png', '.jpeg')):
            image_paths.append(os.path.join(dataset_path, filename))
            labels.append(filename.split('.')[0][7:])
    
    if not image_paths:
        st.warning(f"Không tìm thấy ảnh nào trong thư mục '{dataset_path}'.")
        return None, None

    st.write(f"Đang xử lý {len(image_paths)} ảnh từ dataset...")
    
    index = faiss.IndexFlatL2(VECTOR_DIM)
    label_map = []
    for i, (image_path, label) in enumerate(zip(image_paths, labels)):
        features = extract_feature(image_path, model)
        if features is not None:
            index.add(np.array([features]))
            label_map.append(label)
        
    faiss.write_index(index, FACE_FEATURES_INDEX_FILE)
    np.save(LABEL_MAP_FILE, np.array(label_map))
    st.success(f"Đã tạo FAISS index với {index.ntotal} vector và lưu vào '{FACE_FEATURES_INDEX_FILE}' và '{LABEL_MAP_FILE}'.")
    return index, label_map

def search_employee(query_features, index, label_map):
    """Tìm kiếm nhân viên tương đồng nhất trong index."""
    if index is None or label_map is None:
        return "Hệ thống chưa sẵn sàng. Vui lòng tạo index trước.", None
    
    distances, indices = index.search(np.array([query_features]), 1)
    
    if distances[0][0] < CHECKIN_THRESHOLD:
        employee_index = indices[0][0]
        employee_name = label_map[employee_index]
        return f"Xin chào, {employee_name}! Bạn đã điểm danh thành công.", employee_name
    else:
        return "Không thể nhận diện khuôn mặt. Vui lòng thử lại.", None

# --- Khởi tạo Session State cho trạng thái điểm danh ---
if 'checkin_status' not in st.session_state:
    st.session_state.checkin_status = {}

# --- Giao diện Streamlit ---
st.title("Hệ thống điểm danh khuôn mặt nhân viên")

# Nút tạo cơ sở dữ liệu ở trên cùng
if st.button("Tạo FAISS Index từ Dataset"):
    index, label_map = extract_features_from_dataset(DATASET_PATH, face_recognition_model)
    if label_map is not None:
        st.session_state.checkin_status = {name: "Chưa điểm danh" for name in label_map}

if os.path.exists(FACE_FEATURES_INDEX_FILE) and os.path.exists(LABEL_MAP_FILE):
    st.success(f"Đã tìm thấy FAISS Index '{FACE_FEATURES_INDEX_FILE}'.")
    
    # Chia giao diện thành hai cột chính
    col1, col2 = st.columns([1, 2])

    # Cột 1: Phần điểm danh
    with col1:
        st.header("Điểm danh")
        uploaded_file = st.file_uploader("Tải lên ảnh của bạn để điểm danh:", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Ảnh được tải lên.", use_container_width=True)
            
            try:
                index = faiss.read_index(FACE_FEATURES_INDEX_FILE)
                label_map = np.load(LABEL_MAP_FILE)
                
                query_features = extract_feature(uploaded_file, face_recognition_model)
                if query_features is not None:
                    result, employee_name = search_employee(query_features, index, label_map)
                    st.write(result)
                    
                    if employee_name and employee_name in st.session_state.checkin_status:
                        st.session_state.checkin_status[employee_name] = "Đã điểm danh"
                        st.rerun()
            except Exception as e:
                st.error(f"Đã xảy ra lỗi không mong muốn trong quá trình xử lý: {e}")

    # Cột 2: Danh sách nhân viên
    with col2:
        st.header("Danh sách nhân viên")
        try:
            label_map = np.load(LABEL_MAP_FILE, allow_pickle=True)
            if not st.session_state.checkin_status:
                st.session_state.checkin_status = {name: "Chưa điểm danh" for name in label_map}
            
            # Hiển thị danh sách nhân viên trong 3 cột
            cols = st.columns(3)
            for i, employee in enumerate(label_map):
                with cols[i % 3]:
                    st.markdown(f"**{employee}**")
                    image_path = os.path.join(DATASET_PATH, f"Avatar_{employee}.jpg")
                    if os.path.exists(image_path):
                        st.image(image_path, width=100)
                    else:
                        st.warning("Ảnh không tồn tại")
                    
                    status = st.session_state.checkin_status.get(employee, "Chưa điểm danh")
                    status_color = "green" if status == "Đã điểm danh" else "red"
                    st.markdown(f"<span style='color:{status_color}'>**Trạng thái: {status}**</span>", unsafe_allow_html=True)
                    st.markdown("---")
                    
        except Exception as e:
            st.error(f"Lỗi khi tải danh sách nhân viên: {e}")
            
else:
    st.info("Vui lòng tạo FAISS Index từ Dataset để bắt đầu.")