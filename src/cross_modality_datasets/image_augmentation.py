'''
Created on Jun 4, 2019

@author: ly
'''
'''
hsv means hue,saturation,value
hue means the color, red,blue,green,yellow etc.
saturation express the degree the color far from white.the bigger the saturation is, further from white,
and closer to a specified color.
value is the lightness of color, the bigger the value is, the lighter the color is.

normally, h in range(0,360), s and v in rang(0,1)
but in opencv, h in range(0,180) or range(0,360), s and v in range(0,256)
'''


import numpy as np
import cv2
import math

def change_lightness_contrast(image,max_alpha=0.2,max_beta=50):
    '''
    imgage = image * (1+alpha) + beta
    alpha in (-max_alpha, max_alpha)
    max_beta in (-max_beta, max_beta)
    '''
    # alpha = 2 * np.random.rand() / (1/max_alpha) - max_alpha
    alpha = np.random.uniform(-max_alpha,max_alpha)
    beta = np.random.randint(-max_beta,max_beta)
    transformed= np.clip(image*(1+alpha)+beta,0,255)
    return np.asarray(transformed, dtype=np.uint8)

def random_normalize(image,min_scale=0.5):
    _mini = np.min(image)
    _maxi = np.max(image)
    max_scale = 500 / (_maxi - _mini)
    scale = np.random.rand(1)
    scale = (max_scale - min_scale) * scale + min_scale
    range_ = _maxi - _mini
    drange =  range_ * scale
    dx = (drange - range_) / 2
    alpha = int(np.clip(_mini - dx,0,255))
    beta = int(np.clip(_maxi + dx,0,255))
    alpha = float(_mini - dx)
    beta = float(_maxi + dx)
    image = cv2.normalize(image,None,alpha=alpha,beta=beta,norm_type=cv2.NORM_MINMAX)
    #print(scale,_mini,_maxi,alpha,beta,np.min(image),np.max(image))
    return image


    

def random_distort_hsv(image,h,s,v):
    '''
    all h,s,v are in range(-1,1)
    '''
    hsv = cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    hsv[:,:,0] = np.clip(hsv[:,:,0]*(1+h),0,179)
    hsv[:,:,1] = np.clip(hsv[:,:,1]*(1+s),0,255)
    hsv[:,:,2] = np.clip(hsv[:,:,2]*(1+v),0,255)
    hsv = np.asarray(hsv, dtype=np.uint8)
    bgr = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    return bgr

def blur_image(image,kernel_size=7):
    img = cv2.GaussianBlur(image,(kernel_size,kernel_size),0)
    return img

def sharpen_image(image,kernel_size=7):
    img = blur_image(image, kernel_size)
    sharpen = cv2.addWeighted(image,2,img,-1,0)
    return sharpen

# def random_crop(image,minimum_crop_rate=0.5,maximum_crop_rate=1):
#     h,w = image.shape[:2]
#     start_h = np.random.randint(0,int((1-minimum_crop_rate)/2*h))
#     end_h = np.random.randint(int(start_h+h*minimum_crop_rate),h)
#     start_w = np.random.randint(0,int((1-minimum_crop_rate)/2*w)) 
#     end_w = np.random.randint(int(start_w+w*minimum_crop_rate),w)
#     return image[start_h:end_h,start_w:end_w,:],[start_w,start_h,end_w,end_h]

def random_crop(image,minimum_crop_rate=0.5,maximum_crop_rate=1):
    h,w = image.shape[:2]
    wr,hr = np.random.uniform(minimum_crop_rate,maximum_crop_rate,size=(2,))
    start_h = int(np.random.uniform(0,1-hr)*h)
    end_h = start_h + int(h*hr)
    start_w = int(np.random.uniform(0,1-wr)*w)
    end_w = start_w + int(w*wr)
    return image[start_h:end_h,start_w:end_w,...],[start_w,start_h,end_w,end_h]

def random_rotation(img,max_degree=4,borderValue=None):
    h,w = img.shape[:2]
    degree = np.random.rand(1) * max_degree * 2 - max_degree
    matRotate = cv2.getRotationMatrix2D((h*0.5, w*0.5),float(degree),1)
    if borderValue is None:
        # borderValue = (np.random.randint(0,255),) * 3
        borderValue = (127.5,127.5,127.5)
    img = cv2.warpAffine(img, matRotate, (w,h),borderValue=borderValue)
    return img,matRotate

def crop_and_rotation(image,minimum_crop_rate=0.5,max_degree=45):
    '''
    avoid borderValue in rotation
    '''
    h,w = image.shape[:2]
    min_size = min(h,w) # crop shape is square
    degree = np.random.rand(1) * max_degree * 2 - max_degree
    radian = np.abs(degree) / 180 * math.pi
    wrap_scale = (math.cos(radian) + math.sin(radian))
    max_r = 1 / wrap_scale
    if minimum_crop_rate >= max_r:
        r = max_r
    else:
        r = np.random.uniform(minimum_crop_rate,max_r)
    wrap_r = r * wrap_scale
    wrap_size = int(min_size * wrap_r)
    start_h = np.random.randint(0,max(h-1-wrap_size,1))
    end_h = start_h + wrap_size
    start_w = np.random.randint(0,max(w-1-wrap_size,1))
    end_w = start_w + wrap_size
    wrap_image = image[start_h:end_h,start_w:end_w]
    matRotate = cv2.getRotationMatrix2D((wrap_size*0.5, wrap_size*0.5),float(degree),1)
    wrap_rotate_image = cv2.warpAffine(wrap_image, matRotate, (wrap_size,wrap_size))
    crop_size = int(min_size * r)
    i = int((wrap_size - crop_size) // 2)
    crop_rotate_image = wrap_rotate_image[i:i+crop_size,i:i+crop_size,...]
    Mc0 = np.array([
            [1,0,-start_w],
            [0,1,-start_h],
            [0,0,1]
        ],np.float32)
    Mr = np.concatenate([matRotate,np.array([[0,0,1]],np.float32)])
    Mc1 = np.array([
            [1,0,-i],
            [0,1,-i],
            [0,0,1]
        ],np.float32)
    M = Mc1 @ Mr @ Mc0
    return crop_rotate_image, M

def crop_and_rotation_for_test(image,crop_rate=0.75,degree=30):
    '''
    avoid borderValue in rotation
    '''
    h,w = image.shape[:2]
    min_size = min(h,w) # crop shape is square
    radian = np.abs(degree) / 180 * math.pi
    wrap_scale = (math.cos(radian) + math.sin(radian))
    r = crop_rate
    wrap_r = r * wrap_scale
    wrap_size = int(min_size * wrap_r)
    start_h = np.random.randint(0,max(h-1-wrap_size,1))
    end_h = start_h + wrap_size
    start_w = np.random.randint(0,max(w-1-wrap_size,1))
    end_w = start_w + wrap_size
    wrap_image = image[start_h:end_h,start_w:end_w]
    matRotate = cv2.getRotationMatrix2D((wrap_size*0.5, wrap_size*0.5),float(degree),1)
    wrap_rotate_image = cv2.warpAffine(wrap_image, matRotate, (wrap_size,wrap_size))
    crop_size = int(min_size * r)
    i = int((wrap_size - crop_size) // 2)
    crop_rotate_image = wrap_rotate_image[i:i+crop_size,i:i+crop_size,...]
    Mc0 = np.array([
            [1,0,-start_w],
            [0,1,-start_h],
            [0,0,1]
        ],np.float32)
    Mr = np.concatenate([matRotate,np.array([[0,0,1]],np.float32)])
    Mc1 = np.array([
            [1,0,-i],
            [0,1,-i],
            [0,0,1]
        ],np.float32)
    M = Mc1 @ Mr @ Mc0
    return crop_rotate_image, M
    

def resize_by_scale(image,max_size=1000,return_m = False):
    h,w = image.shape[:-1]
    scale = max(w,h)/max_size
    new_w, new_h = int(w/scale),int(h/scale)
    image = cv2.resize(image,(new_w,new_h))
    return image

def resize_image(image, size=512, return_matrix=True):
    h,w = image.shape[:2]
    sx = size / w
    sy = size / h
    rimage = cv2.resize(image,(size,size))
    M = np.array([[sx,0,0],[0,sy,0],[0,0,1]],dtype=np.float32)
    return rimage, M

def resize_pad_image(image, target_size=512, return_mask=False):
    if len(image.shape) == 3:
        padded = np.zeros((target_size,target_size,image.shape[-1]),np.uint8)
    else:
        padded = np.zeros((target_size,target_size), np.uint8)

    h,w = image.shape[:2]
    scale = target_size / max(h,w)
    new_h, new_w = round(h * scale), round(w * scale)
    rimage = cv2.resize(image,(new_w, new_h))
    padded[:new_h, :new_w] = rimage
    M = np.array([[scale,0,0],[0,scale,0],[0,0,1]],dtype=np.float32)
    if return_mask:
        mask = np.zeros((target_size,target_size),dtype=np.bool_)
        mask[:new_h, :new_w] = True
        return padded, M, mask
    else:
        return padded, M

def random_gauss_noise(image,mean=0,var=0.1):
    image = np.array(image/255, dtype=float)
    var_scale = np.random.rand(1)
    noise = np.random.normal(mean, var*var_scale, (image.shape[0],image.shape[1]))
    if len(image.shape) == 3:
        noise = np.tile(noise,(1,1,image.shape[2]))
    out = image + noise
    out = np.clip(out, 0.0, 1.0)
    out = np.uint8(out*255)
    return out


def random_mask(img,max_mask=20,min_width=32,max_width=100,transparent_mask=True,color_mask=True):
    h,w = img.shape[0:2]
    masks = np.random.randint(1,max_mask)
    for i in range(masks):
        start_h = np.random.randint(0,int(h*0.5))
        end_h = np.random.randint(start_h+10,h)
        start_w = np.random.randint(0,w-max_width)
        end_w = start_w + np.random.randint(min_width,max_width)
        if color_mask:
            val = np.random.randint(0,256,size=(1,1,1))
        mask_weight = 1.0
        if transparent_mask:
            mask_weight = np.random.rand(1)/3
        img[start_h:end_h,start_w:end_w,...] = img[start_h:end_h,start_w:end_w,...]*(1-mask_weight)+val*mask_weight
    return np.asarray(img,dtype=np.uint8)

def random_draw_line(img,num_line=10,min_thick=32, max_thick=100):
    h,w = img.shape[:2]
    mask_img = np.zeros_like(img,np.uint8)
    x = np.random.randint(0,w,size=(num_line))
    y = np.random.randint(0,h,size=(num_line))

    for i in range(num_line//2):
        thick = np.random.randint(min_thick,max_thick)
        b,g,r = np.random.randint(0,255,size=(3))
        cv2.line(mask_img,(x[2*i],y[2*i]),(x[2*i+1],y[2*i+1]),(int(b),int(g),int(r)),thick,cv2.FILLED)

    mask = mask_img > 0
    mask_weight =np.random.rand(1)/3
    img[mask] = img[mask] * (1-mask_weight) + mask_img[mask] * mask_weight
    return img
    

def random_jitter(img,max_jitter=0.2,max_pixel=10):
    h,w = img.shape[:2]
    if max_pixel:
        hp,wp = max_pixel,max_pixel
        dh,dw = np.random.randint(0,2*max_pixel,size=(2)) - max_pixel
        sh = hp + dh
        sw = wp + dw
    else:
        h_jitter = np.random.rand(1) * max_jitter * 2 - max_jitter # range from (-max_jiiter, max_jitter)
        w_jitter = np.random.rand(1) * max_jitter * 2 - max_jitter
        hp = int(h*max_jitter + 0.5)
        wp = int(w*max_jitter + 0.5)
        sh = hp + int(h*h_jitter + 0.5)
        sw = wp + int(w*w_jitter + 0.5)
    nh = h + 2*hp
    nw = w + 2*wp
    if len(img.shape) == 3:
        array = np.ones((nh,nw,3)) * np.random.randint(0,256)
    else:
        array = np.ones((nh,nw)) * np.random.randint(0,256)
    array[hp:hp+h, wp:wp+w,...] = img
    return array[sh:sh+h, sw:sw+w,...],hp-sh,wp-sw

def PepperandSalt(src,percentage):
    NoiseImg=src
    NoiseNum=int(percentage*src.shape[0]*src.shape[1])
    for i in range(NoiseNum):
        randX=np.random.randint(0,src.shape[0]-1)
        randY=np.random.randint(0,src.shape[1]-1)
        if np.random.rand(1)<=0.5:
            NoiseImg[randX,randY]=0  
        else:
            NoiseImg[randX,randY]=255
    return NoiseImg

def random_place(img,img2,min_ratio=0.05, max_ratio=0.5,sigma=10,max_angle=np.pi / 4):
    '''
    overlay img2 onto img with [affine,perspective] transform
    '''
    img2 = np.clip(img2 + 1,0,255)
    h,w = img.shape[:2]
    ratio = np.random.uniform(min_ratio,max_ratio)
    size_x = int(w * ratio)
    size_y = int(h * ratio)
    ltx = np.random.randint(0,w-size_x)
    lty = np.random.randint(0,h-size_y)
    rtx = ltx + size_x
    rty = lty
    rbx = rtx
    rby = rty + size_y
    lbx = ltx
    lby = rby
    

    h_,w_ = img2.shape[:2]
    src = np.array([[0,0],[w_-1,0],[w_-1,h_-1],[0,h_-1]],np.float32)
    tmp = np.array([[ltx,lty],
                        [rtx,rty],
                        [rbx,rby],
                        [lbx,lby]],np.float32)

    
    cx = (ltx + rtx)/2
    cy = (lty + lby)/2
    tmp[:,0] -= cx
    tmp[:,1] -= cy
    angle = np.random.uniform(-max_angle,max_angle)
    R = np.array([[np.cos(angle),-np.sin(angle)],
                    [np.sin(angle),np.cos(angle)]],np.float32)
    _R = np.eye(3)
    _R[:2,:2] = R
    rtmp = np.dot(R,tmp.T).T
    rtmp[:,0] += cx
    rtmp[:,1] += cy
    rtmp[:,0] = np.clip(rtmp[:,0],0,w-1)
    rtmp[:,1] = np.clip(rtmp[:,1],0,h-1)

    AM = cv2.getAffineTransform(src[:-1,:],rtmp[:-1,:])
    tmp_img = cv2.warpAffine(img2,AM,dsize=(w,h))

    dst = [[np.random.normal(p[0],sigma),np.random.normal(p[1],sigma)] for p in rtmp]
    dst = np.asarray(dst,np.float32)
    # dst[:,0] = np.clip(dst[:,0],0,w-1)
    # dst[:,1] = np.clip(dst[:,1],0,h-1)
    
    PM = cv2.getPerspectiveTransform(rtmp,dst)
    warp_img = cv2.warpPerspective(tmp_img,PM,(w,h))

    mask = warp_img > 0
    result = np.uint8(img*(1-mask) + warp_img*mask)
    AM = np.concatenate([AM,np.array([[0,0,1]])],0)
    return result,np.matmul(PM,AM)

def random_process(img):
    img,_,_ = random_jitter(img)
    img = random_mask(img)
    img = random_gauss_noise(img)
    img = blur_image(img, 15)
    # alpha,h,v,s = np.random.rand(4)/2.5 - 0.2
    alpha,h,v,s = np.random.rand(4) - 0.5
    beta = 100
    img = change_lightness_contrast(img, alpha, beta)
    img = random_normalize(img)
    img = random_distort_hsv(img, h, s, v)
    img,_ = random_rotation(img,max_degree=45)
    return img



if __name__ == '__main__':
    query_img = cv2.imread("/home/ly/Pictures/man.jpeg")
    ref_back =cv2.imread("/home/ly/Pictures/woman.jpeg")
    qh,qw = query_img.shape[:2]
    rh,rw = ref_back.shape[:2]
    while True:
        ref_img,M = random_place(ref_back,query_img,min_ratio=0.2,max_ratio=0.8)
        sq_img = query_img.copy()
        src_point = np.array([[qw-1],[qh-1],[1]],np.float32)
        dst_point = np.matmul(M,src_point)
        print(dst_point)
        dst_point = dst_point / dst_point[-1,0]
        cv2.circle(sq_img,(int(src_point[0,0]),int(src_point[1,0])),3,(0,0,255),2)
        cv2.circle(ref_img,(int(dst_point[0,0]),int(dst_point[1,0])),3,(0,0,255),2)
        cv2.imshow("query",sq_img)
        cv2.imshow("ref",ref_img)
        q = cv2.waitKey(0)
        if q == ord("q"):
            cv2.destroyAllWindows()
            break
        
