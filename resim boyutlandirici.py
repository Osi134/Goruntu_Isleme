import glob
import cv2

#klasördeki dosyaları glob ile hepsini tarıyor
for yol in glob.glob("fotolar/*.*"):
    resim = cv2.imread(yol)
   
    if resim is not None:
        yeni_resim = cv2.resize(resim, (1024, 768))
        cv2.imshow("Resim", yeni_resim)
       
        #Entera basınca resim ilerliyor kodu 13
        while True:
            tus = cv2.waitKey(0)
            if tus == 13:
                break

#Resim bitince kapanıyor
cv2.destroyAllWindows()