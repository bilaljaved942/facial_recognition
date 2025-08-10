import cv2
import os
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# model to extract faces and their embeddings
face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0)

# --- Load stored face embeddings ---
stored_embeddings = []
names = []

data_dir = 'data'
for person_name in os.listdir(data_dir):
    person_dir = os.path.join(data_dir, person_name)
    if os.path.isdir(person_dir):
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            faces = face_app.get(img)
            if faces:
                emb = faces[0].embedding
                stored_embeddings.append(emb)
                names.append(person_name)

stored_embeddings = np.array(stored_embeddings)

# --- Webcam ---
cap = cv2.VideoCapture("/dev/video0")

print("[INFO] Starting webcam. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = face_app.get(frame)
    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        emb = face.embedding.reshape(1, -1)

        similarities = cosine_similarity(emb, stored_embeddings)[0]
        max_idx = np.argmax(similarities)
        max_sim = similarities[max_idx] 
        if max_sim > 0.5:
            matched_name = names[max_idx]
            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{matched_name}: {max_sim:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else: 
            matched_name="Unknown"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"{matched_name}: {max_sim:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()




# import cv2
# import os
# import numpy as np
# from datetime import datetime
# from insightface.app import FaceAnalysis

# # Initialize face recognition model
# app = FaceAnalysis(providers=['CPUExecutionProvider'])
# app.prepare(ctx_id=0, det_size=(640, 640))

# # Load known faces
# known_embeddings = []
# known_names = []
# data_dir = "data"

# for name in os.listdir(data_dir):
#     person_dir = os.path.join(data_dir, name)
#     if os.path.isdir(person_dir):
#         for img_name in os.listdir(person_dir):
#             img_path = os.path.join(person_dir, img_name)
#             img = cv2.imread(img_path)
#             faces = app.get(img)
#             if faces:
#                 known_embeddings.append(faces[0].normed_embedding)
#                 known_names.append(name)

# known_embeddings = np.array(known_embeddings)

# # Start webcam
# cap = cv2.VideoCapture("/dev/video2")

# frame_count = 0          # Counter for frame skipping
# SKIP_FRAMES = 5          # Process 1 frame out of every 5

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame_count += 1
#     if frame_count % SKIP_FRAMES != 0:
#         continue  # Skip this frame

#     faces = app.get(frame)

#     for face in faces:
#         emb = face.normed_embedding
#         distances = np.linalg.norm(known_embeddings - emb, axis=1)
#         min_dist = np.min(distances)
#         idx = np.argmin(distances)

#         if min_dist < 0.8:
#             name = known_names[idx]
#             label = f"{name} ({datetime.now().strftime('%H:%M:%S')})"
#         else:
#             name = "Unknown"
#             label = f"{name} ({datetime.now().strftime('%H:%M:%S')})"

#         # Draw face box & label
#         x1, y1, x2, y2 = face.bbox.astype(int)
#         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.putText(frame, label, (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

#     cv2.imshow("Face Recognition", frame)

#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break

# cap.release()
# cv2.destroyAllWindows()
