import cv2, os, numpy as np, pandas as pd, onnxruntime as ort
from datetime import datetime
from PIL import Image, ImageTk
import customtkinter as ctk
import Independent_project

# ================== THEME ==================
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ================== PATHS ==================
known_dir = "known_images"
Models_dir = "Models"
Excel_path = "attendance.xlsx"

# ================== MODELS ==================
face_net = cv2.dnn.readNetFromCaffe(
    os.path.join(Models_dir,"deploy.prototxt"),
    os.path.join(Models_dir,"res10_300x300_ssd_iter_140000.caffemodel")
)

facenet_session = ort.InferenceSession(
    os.path.join(Models_dir,"facenet.onnx"),
    providers=["CPUExecutionProvider"]
)

# ================== PARAMS ==================
FACE_CONF = 0.45
DIST_THRESHOLD = 1.1

# ================== EXCEL ==================
if not os.path.exists(Excel_path):
    pd.DataFrame(columns=["Name","Timestamp"]).to_excel(Excel_path,index=False)

# ================== LOGIC ==================
def detect_face(img):
    h,w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img,1.0,(300,300),(104,177,123))
    face_net.setInput(blob)
    det = face_net.forward()

    best=None; confmax=0
    for i in range(det.shape[2]):
        conf = det[0,0,i,2]
        if conf>FACE_CONF and conf>confmax:
            box = det[0,0,i,3:7]*np.array([w,h,w,h])
            best = tuple(box.astype(int))
            confmax=conf
    return best

def get_embedding(face):
    face=cv2.resize(face,(368,368))
    face=face.astype("float32")/255
    face=np.transpose(face,(2,0,1))
    face=np.expand_dims(face,0)
    emb=facenet_session.run(None,{facenet_session.get_inputs()[0].name:face})[0][0]
    return emb/np.linalg.norm(emb)

def mark_attendance(name):
    if name=="Unknown": return
    df=pd.read_excel(Excel_path)
    today=datetime.now().strftime("%Y-%m-%d")
    if not ((df["Name"]==name)&(df["Timestamp"].str.startswith(today))).any():
        df.loc[len(df)]=[name,datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
        df.to_excel(Excel_path,index=False)

# ================== LOAD KNOWN ==================
known={}
for f in os.listdir(known_dir):
    if f.lower().endswith((".jpg",".png",".jpeg")):
        img=cv2.imread(os.path.join(known_dir,f))
        box=detect_face(img)
        if box:
            x1,y1,x2,y2=box
            known[os.path.splitext(f)[0]]=get_embedding(img[y1:y2,x1:x2])

def recognize(emb):
    name="Unknown"; mind=999
    for k,v in known.items():
        d=np.linalg.norm(v-emb)
        if d<mind:
            mind=d; name=k
    return name if mind<DIST_THRESHOLD else "Unknown"

# ================== UI ==================
app=ctk.CTk()
app.title("AI Face Attendance System")
app.geometry("1100x600")

cam_label=ctk.CTkLabel(app,text="")
cam_label.place(x=20,y=20)

name_var=ctk.StringVar(value="Waiting...")
status=ctk.CTkLabel(app,textvariable=name_var,font=("Arial",24))
status.place(x=850,y=120)

cap=None; running=False

def start():
    global cap,running
    cap=cv2.VideoCapture(0)
    running=True
    update()

def stop():
    global running
    running=False
    if cap: cap.release()
    name_var.set("Stopped")

def update():
    if not running: return
    ret,frame=cap.read()
    if ret:
        box=detect_face(frame)
        if box:
            x1,y1,x2,y2=box
            face=frame[y1:y2,x1:x2]
            if face.size>0:
                name=recognize(get_embedding(face))
                name_var.set(name)
                mark_attendance(name)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

        img=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        img=ImageTk.PhotoImage(Image.fromarray(img).resize((800,500)))
        cam_label.configure(image=img)
        cam_label.image=img

    app.after(10,update)

ctk.CTkButton(app,text="▶ START",command=start,width=180).place(x=850,y=220)
ctk.CTkButton(app,text="⏹ STOP",command=stop,width=180).place(x=850,y=280)

app.mainloop()
