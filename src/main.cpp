#include<iostream>
#include<opencv2/opencv.hpp>
#include"armor.h"
#include<vector>
#include<memory>
#include<fstream>//读取文件
#include<sstream>//字符串处理
#include<map>//存储配置
#include<ctime>    
#include<random>   

using namespace std;
using namespace cv;

map<string,string>loadConfig(const std::string&configFile){
map<string,string>config;
ifstream file(configFile);//配置读取函数
    
if(!file.is_open()){
    cerr<< "无法打开配置文件: "<<configFile<<endl;
    return config;
    }
    
string line;
while(getline(file,line)){//跳过空行和注释行
    if(line.empty()||line[0]==';'||line[0]=='#'){
        continue;
    }

        size_t equalPos=line.find('=');//查找等号位置
        if(equalPos!=string::npos){
            string key=line.substr(0,equalPos);//键
            string value=line.substr(equalPos+1);//值
            
            key.erase(0,key.find_first_not_of(" \t"));//去除空格
            key.erase(key.find_last_not_of(" \t")+1);
            value.erase(0,value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t")+1);
            
            config[key]=value;
        }
    }
    
    file.close();
    return config;
}

//辅助函数:获取整数值
int getConfigValue(const map<string,string>&config,const string& key,int defaultValue){
    auto it=config.find(key);
    if (it!=config.end()){
        return stoi(it->second);//转换为整型
    }
    return defaultValue;
}

//辅助函数：获取字符串值
string getConfigString(const map<string,string>&config,const string&key,const string& defaultValue){
    auto it=config.find(key);
    if (it!=config.end()){
        return it->second;
    }
    return defaultValue;
}

struct ArmorTarget{//装甲板目标结构体
    double score;
    int digit;
    double distance;
    Rect boundingbox;
    Point2f center;
    KalmanFilter kf;
    bool initialized;
    double lastUpdateTime;//时间记录
};

double calculateScore(int digit,double distance){//计算得分
    double digitPriority=0.0;
    if(digit==1)
        digitPriority=1.0;//英雄
    double distanceFactor=1.0/(1+distance);
    return 0.6*digitPriority+0.4*distanceFactor*100;//权重
}

void initializeKalman(KalmanFilter& kf,const Point2f& pos){
    kf.init(4,2,0,CV_32F);//设置维度状态向量4维,测量向量2维

    kf.transitionMatrix=(cv::Mat_<float>(4,4)<< 
        1,0,1,0,
        0,1,0,1,
        0,0,1,0,
        0,0,0,1);//状态转移矩阵

kf.statePre=(Mat_<float>(4,1)<<pos.x,pos.y,0,0);//初始化状态
kf.statePost=kf.statePre;

 kf.processNoiseCov=(cv::Mat_<float>(4,4)<<//协方差矩阵
        1e-4, 0, 0, 0,
        0, 1e-4, 0, 0,
        0, 0, 1e-4, 0,
        0, 0, 0, 1e-4);

    kf.measurementMatrix=(cv::Mat_<float>(2,4)<<//测量矩阵
        1,0,0,0,
        0,1,0,0);

    kf.measurementNoiseCov=(cv::Mat_<float>(2,2)<<//测量噪声矩阵，准小否大
        1e-1, 0,
        0, 1e-1);

    kf.errorCovPre=(cv::Mat_<float>(4,4)<<//协方差矩阵，不确定性，准小否大

        1,0,0,0,
        0,1,0,0,
        0,0,1,0,
        0,0,0,1);

    kf.errorCovPost=kf.errorCovPre.clone();//协方差矩阵初始化
}


/*string generateUniqueFilename(const string& prefix="armor_digit",const string& extension=".png") {
    
    time_t now=time(0);//获取当前时间
    tm *ltm=localtime(&now);
    
    auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(//获取毫秒
        std::chrono::system_clock::now().time_since_epoch()
    ).count()%1000;
    
    static std::random_device rd;//生成随机数
    static std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1000, 9999);
    
    
    char buffer[100];//格式化文件名
    sprintf(buffer,"%s_%04d%02d%02d_%02d%02d%02d_%03d_%d%s",
            prefix.c_str(),
            1900+ltm->tm_year,1+ltm->tm_mon,ltm->tm_mday,
            ltm->tm_hour,ltm->tm_min,ltm->tm_sec,
            (int)ms,
            dis(gen),
            extension.c_str());
    
    return string(buffer);
}*///截取数字

int main()
{ 
    Mat cameraMatrix=(Mat_<double>(3,3)<< 
    1.7774091341308808e+03,0.,7.1075979428865026e+02,
    0.,1.7754170626354828e+03,5.3472407285624729e+02,
    0.,0.,1.);
    
    Mat distCoeffs=(Mat_<double>(1,5)<< 
    -5.6313426428564950e-01,1.8301501710641366e-01,
    1.9661478907901904e-03,9.6259122849674621e-04,
    5.6883803390679100e-01);//相机参数

    vector<Point3f> objectPoints;
    objectPoints.push_back(Point3f(-67.5f,27.5f,0));// 左上
    objectPoints.push_back(Point3f(-67.5f,0.0f,0));// 左中
    objectPoints.push_back(Point3f(-67.5f,-27.5f,0));// 左下
    
    objectPoints.push_back(Point3f(67.5f,27.5f,0));// 右上
    objectPoints.push_back(Point3f(67.5f,0.0f,0));// 右中
    objectPoints.push_back(Point3f(67.5f,-27.5f,0));// 右下

    string trainingDataPath="./training_data";//训练数据路径
    string modelPath="digital_model.dat";
    if(trainDigitRecognizer(trainingDataPath, modelPath)) 
        cout<< "✅ 模型训练成功！"<<endl;
     else 
        cerr<< "❌ 模型训练失败！"<<endl;
    
    vector<Mat> digitTemplates;
    vector<int> digitLabels;//数字标签
    if(loadDigitRecognizer(modelPath, digitTemplates, digitLabels))
    cout << "✅ 数字识别模型加载成功！"<<endl;
    else{
    cerr<< "❌ 数字识别模型加载失败！"<<endl;
    return -1;
    }

    Mat frame,hsvimage,binary;
    Mat deepCopyFrame;
    Mat shallowCopyFrame;
    Mat gray,thresh;//灰度，数字提取
    Mat kernel=getStructuringElement(MORPH_RECT,Size(3,3));

    auto config=loadConfig("/home/wgr/advanced/config.ini");//读取配置文件
    if(config.empty())
        cerr<<"❌ 配置文件加载失败，使用默认参数"<<endl;

    string colorMode=getConfigString(config,"Color.Mode","Blue");
    cout<<"✅ 读取到的颜色模式: "<<colorMode<<endl;

    string videoPath;
    if(colorMode=="Blue")
        videoPath=getConfigString(config,"Video.BluePath","blue.avi");
    else if(colorMode=="Red") 
        videoPath=getConfigString(config,"Video.RedPath","red.avi");
    cout<<"✅ 视频路径: "<<videoPath<<endl;    

    if(videoPath.empty()){
        cerr<<"❌ 视频路径为空，请检查配置文件！"<<endl;
        return -1;
    }

    VideoCapture cap(videoPath);
    if(!cap.isOpened()){
        cerr<< "❌ 无法打开视频文件: "<<videoPath<<endl;
        return -1;
}
    
    namedWindow("video",WINDOW_AUTOSIZE);
    //namedWindow("hsv",WINDOW_AUTOSIZE);
    namedWindow("binary",WINDOW_AUTOSIZE);
    //namedWindow("thresh",WINDOW_AUTOSIZE);

    int hue_min,hue_max,sat_min,sat_max,val_min,val_max;
    int min_area,max_area;
    
    if (colorMode=="Blue"){
        hue_min=getConfigValue(config,"Color.Blue_HueMin",86);
        hue_max=getConfigValue(config,"Color.Blue_HueMax",96);
        sat_min=getConfigValue(config,"Color.Blue_SatMin",200);
        sat_max=getConfigValue(config,"Color.Blue_SatMax",250);
        val_min=getConfigValue(config,"Color.Blue_ValMin",160);
        val_max=getConfigValue(config,"Color.Blue_ValMax",255);
        min_area=getConfigValue(config,"Area.Blue_MinArea",0);
        max_area=getConfigValue(config,"Area.Blue_MaxArea",1500);
    }else if(colorMode=="Red"){
        hue_min=getConfigValue(config,"Color.Red_HueMin",0);
        hue_max=getConfigValue(config,"Color.Red_HueMax",35);
        sat_min=getConfigValue(config,"Color.Red_SatMin",230);
        sat_max=getConfigValue(config,"Color.Red_SatMax",255);
        val_min=getConfigValue(config,"Color.Red_ValMin",200);
        val_max=getConfigValue(config,"Color.Red_ValMax",255);
        min_area=getConfigValue(config,"Area.Red_MinArea",0);   
        max_area=getConfigValue(config,"Area.Red_MaxArea",2000); 
    }else{
        cerr<<"❌ 不支持的颜色模式 ";
        waitKey(0);
        destroyAllWindows();
        cap.release();
        return 0;

    }
    
    

    /*int hue_min=88,hue_max=92;
    int sat_min=0,sat_max=130;
    int val_min=160,val_max=255;//blue初始化范围*/

    /*int hue_min=0,hue_max=35;
    int sat_min=230,sat_max=255;
    int val_min=200,val_max=255;//red初始化范围*/

    createTrackbar("hue_min","binary",&hue_min,180);
    createTrackbar("hue_max","binary",&hue_max,180);
    createTrackbar("sat_min","binary",&sat_min,255);
    createTrackbar("sat_max","binary",&sat_max,255);
    createTrackbar("val_min","binary",&val_min,255);
    createTrackbar("val_max","binary",&val_max,255);//创建滑动条

    int min_area_track=min_area;
    int max_area_track=max_area;
    createTrackbar("Min Area","video",&min_area_track,5000);
    createTrackbar("Max Area","video",&max_area_track,5000);

    
    int num=cap.get(CAP_PROP_FRAME_COUNT);
    double fps=cap.get(CAP_PROP_FPS);

    bool isPaused=false;
    while(1){
        bool sucess=false;
        if(!isPaused){
            sucess =cap.read(frame);
        }//读取视频
        
        if(!isPaused&&(!sucess||frame.empty())){
            
            cap.release();  // 释放当前视频捕获对象
            cap.open(videoPath);  // 重新打开视频文件
            if(!cap.isOpened()){
                cerr << "❌ 无法重新打开视频文件: "<< videoPath<< endl;
                break;
            }
            continue; 
            waitKey(0);
            break;
        }
        if(isPaused&&frame.empty()){
        int key=waitKey(30);
        if(key=='q')
            break;
        else if(key==' ')
            isPaused= isPaused;
        continue;
    }
    //for(int i=0;i<=num-1;i++){
        //cap.read(frame);

        static double lastTime=(double)getTickCount();
        double currentTime=(double)getTickCount();
        double timeDifferent=(currentTime-lastTime)/getTickFrequency();
        double fps=1.0/timeDifferent;
        lastTime=currentTime;
        string fpsText = "FPS: "+to_string(fps);
        putText(deepCopyFrame,fpsText,Point(frame.cols-150,30),FONT_HERSHEY_SIMPLEX,0.8,Scalar(255,255,0),2);
        //显示帧率

        if(frame.empty()){
            continue;
        }

        if(!isPaused){

        //GaussianBlur(frame,frame,Size(3,3),0);//高斯模糊

        /*if(!frame.empty()) {
            Mat yuv;
            cvtColor(frame,yuv,COLOR_BGR2YUV);
            vector<Mat> yuvChannels;
            split(yuv,yuvChannels);
            equalizeHist(yuvChannels[0],yuvChannels[0]);//直方图均衡
            merge(yuvChannels,yuv);//
            cvtColor(yuv,frame,COLOR_YUV2BGR);
}*/

        /*int roiX=frame.cols/4;  
        int roiY=frame.rows/4;  
        int roiWidth=frame.cols/2;  
        int roiHeight=frame.rows/2;  

        Rect roi(roiX,roiY,roiWidth,roiHeight);
        Mat roiFrame=frame(roi); 
        Mat roiHsvImage;*/

        frame.copyTo(deepCopyFrame);//深拷贝
        shallowCopyFrame=frame;//浅拷贝


        cvtColor(frame,hsvimage,COLOR_BGR2HSV);
        //equalizeHist(hsvimage,hsvimage);
        
        Scalar lower_color(hue_min,sat_min,val_min);
        Scalar upper_color(hue_max,sat_max,val_max);//创建范围

        inRange(hsvimage,lower_color,upper_color,binary);
        //binary=~binary;//反色
        medianBlur(binary, binary,3);//中值滤波

        
        dilate(binary,binary,kernel,Point(-1,-1),2);
        //erode(binary,binary,kernel,Point(-1,-1),2);
        

        

        vector<vector<Point>> contours;
        vector<Vec4i> hierarchy;
        findContours(binary,contours,hierarchy,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
        //drawContours(frame, contours, -1, Scalar(0,0,255),2);
        vector<vector<Point>> validContours;
        for(size_t i=0;i<contours.size();i++){//遍历
            double area = contourArea(contours[i]);
            if(area<max_area_track&&area>min_area_track){
            validContours.push_back(contours[i]);
            Rect boundingBox = boundingRect(contours[i]);//获取最小外接矩形
            //rectangle(frame, boundingBox, Scalar(0,255,0), 2);//画矩形

             Moments m = moments(contours[i]);
                if(m.m00 != 0){
                    Point center(cvRound(m.m10/m.m00),cvRound(m.m01/m.m00));
                    circle(deepCopyFrame,center,3,Scalar(255,0,0),-1);}//画圆
        }

            RotatedRect minRect = minAreaRect(contours[i]);//旋转
            Point2f vertices[4];//创建顶点
            minRect.points(vertices);
            for (int j=0;j<4;j++) {
                line(deepCopyFrame,vertices[j], vertices[(j+1)%4], Scalar(0,255,0), 2);
            }
        }   //装甲板框

        //cvtColor(hsvimage,gray,COLOR_BGR2GRAY);//转灰度
        //adaptiveThreshold(gray,thresh,255,ADAPTIVE_THRESH_GAUSSIAN_C,THRESH_BINARY,11,2);//阈值
        /*if(contours.size()>=2){
            Rect left=boundingRect(contours[0]);
            Rect right=boundingRect(contours[1]);
            Mat kernel_num=getStructuringElement(MORPH_RECT,Size(3,3));//创建数字提取结构
            dilate(thresh,thresh,kernel_num,Point(-1,-1),1);
            erode(thresh,thresh,kernel_num,Point(-1,-1),1);
            if(left.x>right.x)
                swap(left,right);//左右
            int roi_x = left.x + left.width;
            int roi_y = max(left.y, right.y);
            int roi_width = right.x - (left.x + left.width);
            int roi_height = min(left.height, right.height);
             Rect number_roi;//创建ROI
             number_roi = Rect(roi_x, roi_y, roi_width, roi_height);
            Mat number_region=thresh(number_roi);//获取ROI
            rectangle(frame,number_roi,Scalar(0,0,255),2);//原图标记
        }*/

        vector<ArmorTarget> currentTargets;

        if(validContours.size() >= 2){
            for(size_t p=0; p<validContours.size()-1; p++){
                for(size_t q=p+1; q<validContours.size(); q++){
                    Rect box1 = boundingRect(validContours[p]);
                    Rect box2 = boundingRect(validContours[q]);//灯条

                    /*Rect leftBox,rightBox;
                    int leftIndex,rightIndex;
                    if(box1.x<box2.x){
                        leftBox=box1;
                        rightBox=box2;
                        leftIndex=p;
                        rightIndex=q;
                    }else{
                        leftBox=box2;
                        rightBox=box1;
                        leftIndex=q;
                        rightIndex=p;
                    }*///左右

                    float heightRatio=min(box1.height,box2.height)/(float)max(box1.height,box2.height);
            
                    int center1_x=box1.x+box1.width/2;//宽度距离限制
                    int center2_x=box2.x+box2.width/2;
                    int distance=abs(center1_x-center2_x);
                    float avgWidth=(box1.width+box2.width)/2.0f;
        
                    float distanceWidthRatio=distance/avgWidth;//距离与宽度的比例
            
                    bool heightSimilar=heightRatio>0.75;//高度近似
        
                    bool distanceValid=distanceWidthRatio>0.8&&distanceWidthRatio<6.5;//宽度距离限制
            
                    float heightDifferent=abs(box1.height-box2.height);
                    float heightAverage=(box1.height+box2.height)/2.0;
                    bool heightDiffAcceptable=heightDifferent<10;
                    
                    if(heightSimilar&&distanceValid&&heightDiffAcceptable){
                        int x = min(box1.x,box2.x);
                        int y = min(box1.y,box2.y);
                        int width = max(box1.x+box1.width,box2.x +box2.width)-x;
                        int height = max(box1.y+box1.height,box2.y+box2.height)-y;
                        int armorArea=width*height;//面积
                        if(width<400&&armorArea<23000&&box1.height/box1.width>1.8&&box2.height/box2.width>1.8){
                        Rect armorPlate(x,y,width,height);
                        //rectangle(frame, armorPlate, Scalar(0,255,255), 2); 
                        Point armorCenter=Point(armorPlate.x + armorPlate.width/2,armorPlate.y + armorPlate.height/2);
                        //装甲板                           
                        //circle(frame, armorCenter, 10, Scalar(0,255,255),1);

                        int rectWidth = 30;
                        int rectHeight = 50;
                        int rectX = armorCenter.x- rectWidth/2;
                        int rectY = armorCenter.y - rectHeight/2;
                        
                        if(rectX<0)rectX=0;//添加边界检查
                        if(rectY<0)rectY=0;
                        if(rectX+rectWidth>frame.cols)rectWidth=frame.cols-rectX;
                        if(rectY+rectHeight>frame.rows)rectHeight=frame.rows-rectY;

                        
                        if(rectWidth<=0||rectHeight<=0) 
                        continue;//确保尺寸有效


                        Rect newRect(rectX, rectY, rectWidth, rectHeight);
                        //rectangle(frame, newRect, Scalar(0, 255, 255), 2);//数字框，矫正

                        Point2f center1(box1.x+box1.width/2,box1.y+box1.height/2);
                        Point2f center2(box2.x+box2.width/2,box2.y+box2.height/2);

                        vector<Point2f> imagePoints;
                        imagePoints.push_back(Point2f(box1.x,box1.y));//左上
                        imagePoints.push_back(Point2f(box1.x,box1.y+box1.height/2));//左中
                        imagePoints.push_back(Point2f(box1.x,box1.y+box1.height));//左下
                        imagePoints.push_back(Point2f(box2.x+box2.width,box2.y));//右上
                        imagePoints.push_back(Point2f(box2.x+box2.width,box2.y+box2.height/2));//右中
                        imagePoints.push_back(Point2f(box2.x+box2.width,box2.y+box2.height));//右下

                        Mat rvec,tvec;

                        if(objectPoints.size()!=imagePoints.size()||objectPoints.size()< 4)
                            continue;//点数不匹配或过少

                        if(objectPoints.empty()||imagePoints.empty())
                            continue;

                        if(cameraMatrix.empty()||distCoeffs.empty())
                            continue;//检查矩阵是否为空

                        bool ans=solvePnP(objectPoints,imagePoints,cameraMatrix,distCoeffs,rvec,tvec);//旋转平移向量
                        float dist=sqrt(tvec.at<double>(0,0)*tvec.at<double>(0,0)+tvec.at<double>(1,0)*tvec.at<double>(1,0)+tvec.at<double>(2,0)*tvec.at<double>(2,0));//距离
                        
                        float angle=atan2(center2.y-center1.y,center2.x-center1.x)*180/3.1415926;
                        RotatedRect numberRect;
                        numberRect.center= Point2f(armorCenter.x, armorCenter.y);//中心点
                        numberRect.size = Size2f(rectWidth, rectHeight);//尺寸
                        numberRect.angle = angle;//角度
                        Point2f rectPoints[4];
                        numberRect.points(rectPoints);
                        /*for(int s=0;s<4;s++){
                            line(frame, rectPoints[s], rectPoints[(s+1)%4], Scalar(0, 255, 255), 2);
                        }*/

                        vector<Point2f> targetPoints;
                        targetPoints.push_back(Point2f(0,0));//左上
                        targetPoints.push_back(Point2f(rectWidth,0));//右上
                        targetPoints.push_back(Point2f(rectWidth,rectHeight));//右下
                        targetPoints.push_back(Point2f(0,rectHeight));//左下

                        vector<Point2f> sourcePoints;//源点排序
                        int topLeftIdx=0;
                        float minSum=rectPoints[0].x+rectPoints[0].y;
                        for(int i=1;i<4;i++){
                            float sum=rectPoints[i].x+rectPoints[i].y;
                            if(sum<minSum){
                                minSum=sum;
                                topLeftIdx=i;
                            }
                        }

                        sourcePoints.push_back(rectPoints[topLeftIdx]);//左上
                        sourcePoints.push_back(rectPoints[(topLeftIdx+1)%4]);//右上
                        sourcePoints.push_back(rectPoints[(topLeftIdx+2)%4]);//右下
                        sourcePoints.push_back(rectPoints[(topLeftIdx+3)%4]);//左下

                        bool validPoints=true;//检查点是否合法
                        for(const auto& pt:sourcePoints){
                            if(pt.x<0||pt.y<0||pt.x>=shallowCopyFrame.cols||pt.y>=shallowCopyFrame.rows){
                                validPoints=false;
                                break;
                            }
                        }

                        Mat perspectiveMatrix=getPerspectiveTransform(sourcePoints,targetPoints);//透视变换
                        Mat correctedNumberRegion;
                        warpPerspective(shallowCopyFrame,correctedNumberRegion,perspectiveMatrix,Size(rectWidth, rectHeight));

                        Mat grayNumber;
                        cvtColor(correctedNumberRegion,grayNumber,COLOR_BGR2GRAY);//灰度，预处理
                        equalizeHist(grayNumber,grayNumber);//直方图均衡
                        int recognizedDigit = recognizeDigit(grayNumber,digitTemplates,digitLabels);

                        if(rvec.empty()||tvec.empty()){
                            cerr<<"❌ rvec 或 tvec 矩阵为空，跳过该装甲板"<<endl;
                            continue;
                            }
    
                        if(rvec.rows!=3||rvec.cols!=1||tvec.rows!=3||tvec.cols!=1){// 检查矩阵维度是否正确
                            cerr <<"❌ 矩阵维度不正确，rvec: "<<rvec.rows<<"x"<<rvec.cols 
                                 <<", tvec: "<<tvec.rows<<"x"<<tvec.cols<<endl;
                            continue;
                        }
    
                        bool hasInvalidValue = false;// 检查矩阵元素是否为有效数值
                        for(int i = 0; i < 3; i++){
                            if(isnan(rvec.at<double>(i,0))||isinf(rvec.at<double>(i,0))||
                                isnan(tvec.at<double>(i,0))||isinf(tvec.at<double>(i,0))){
                                hasInvalidValue=true;
                                break;
                                }
                            }
    
                        if(hasInvalidValue){
                            cerr<<"❌ 矩阵包含无效值 (NaN/Inf)"<<endl;
                            continue;
                        }
    
    
                        if(dist<=0||dist>10000){// 检查距离是否合理
                            cerr<<"❌ 距离值不合理: "<<dist<<endl;
                            continue;
                        }

                        unique_ptr<Armor> armor;
                        switch(recognizedDigit){
                            case 1:
                                armor=make_unique<Armor1>(rvec,tvec,dist);
                                break;
                            case 2:
                                armor=make_unique<Armor2>(rvec,tvec,dist);
                                break;
                            case 3:
                                armor=make_unique<Armor3>(rvec,tvec,dist);
                                break;
                            case 4:
                                armor=make_unique<Armor4>(rvec,tvec,dist);
                                break;
                            case 5:
                                armor=make_unique<Armor5>(rvec,tvec,dist);
                                break;
                            default:
                                break;//智能指针
                }
                        if(recognizedDigit!=-1){
                            string digitText=to_string(recognizedDigit);
                            for(int s=0;s<4;s++){
                            line(deepCopyFrame, rectPoints[s], rectPoints[(s+1)%4], Scalar(0, 255, 255), 2);
                        }
                            //circle(frame, armorCenter, 10, Scalar(0,255,255),1);
                            //putText(frame,digitText,Point(newRect.x,newRect.y+newRect.height), 
                            //FONT_HERSHEY_SIMPLEX,1,Scalar(0, 255, 0),3);//显示数字

                            /*string filename=generateUniqueFilename("armor_digit_"+to_string(recognizedDigit));
                            Mat grayNumberRegion;
                            cvtColor(correctedNumberRegion,grayNumberRegion,COLOR_BGR2GRAY);//转换为灰度图
                            bool saved=imwrite(filename,grayNumberRegion);//保存灰度图
                            if(saved){
                                cout<<"Saved armor digit image: "<<filename<<endl;
                            }else{
                                cerr<<"Failed to save image: "<<filename<<endl;
                            }*/

                            ArmorTarget target;
                            target.center=armorCenter;
                            target.distance=dist;
                            target.digit=recognizedDigit;
                            target.boundingbox=armorPlate;
                            target.score=calculateScore(recognizedDigit,dist);
                            target.initialized=false;
                            target.lastUpdateTime=currentTime;//初始化时间戳
                            currentTargets.push_back(target);

                            string scoreText=to_string(target.score);
                            Point scorePosition(armorPlate.x+armorPlate.width-50,armorPlate.y+armorPlate.height-30);
                            //putText(frame,scoreText,scorePosition,FONT_HERSHEY_SIMPLEX,0.5,Scalar(0, 255, 0),2);//显示分数

                            cout<<"检测到装甲板数字: "<<recognizedDigit 
                                <<", 距离: "<<dist 
                                <<", 旋转矩阵: "<<rvec.rows <<"x"<<rvec.cols
                                <<", 平移矩阵: "<<tvec.rows <<"x"<<tvec.cols<<endl;
                        }
                       
                        }//规避错位
                    }
                }
            }
        }

        for(auto& target:currentTargets){//遍历当前目标
            if(!target.initialized){ 
                initializeKalman(target.kf,target.center);//初始化卡尔曼滤波器
                target.initialized=true;
                target.lastUpdateTime=currentTime;//记录初始化时间
            }
            else{//计算时间差并更新转移矩阵
                double dt = (currentTime - target.lastUpdateTime) / getTickFrequency();
                //更新转移矩阵以考虑实际时间差
                target.kf.transitionMatrix=(cv::Mat_<float>(4,4)<< 
                    1, 0, dt,0,
                    0, 1, 0, dt,
                    0, 0, 1, 0,
                    0, 0, 0, 1);
                    
                target.lastUpdateTime=currentTime;//更新时间戳
            }

            target.kf.predict();//预测
            Mat measurement=(Mat_<float>(2,1)<<target.center.x,target.center.y);//测量向量
            target.kf.correct(measurement);//更新
            double flightTime=target.distance/25.0;

            Mat prediction=target.kf.statePre;//预测向量
            Point2f predictedPos(prediction.at<float>(0),prediction.at<float>(1));

            circle(deepCopyFrame,predictedPos,8,Scalar(0,0,255),2);
        }

        if(!currentTargets.empty()){
            int bestIndex=0;//最佳装甲板索引
            double maxScore=currentTargets[0].score;
            for(size_t i=1;i<currentTargets.size();i++){
                if(currentTargets[i].score>maxScore){
                    maxScore=currentTargets[i].score;
                    bestIndex=i;
                }
            }
            Point bestCenter=currentTargets[bestIndex].center;
            circle(deepCopyFrame,bestCenter,5,Scalar(255,0,0),2);
        }

        }
        imshow("video",deepCopyFrame);
        //imshow("hsv",hsvimage);
        imshow("binary",binary);
        //imshow("thresh",thresh);
        int key=waitKey(30);
        if(key=='q')
            break;
        else if(key==' ')
            isPaused=!isPaused;
    //}
}
    //waitKey(0);
    destroyAllWindows();
    cap.release();
    return 0;

}

