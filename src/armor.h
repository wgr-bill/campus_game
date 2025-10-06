#ifndef ARMOR_H
#define ARMOR_H
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class Armor
{ 
    protected:
    cv::Mat rvec;
    cv::Mat tvec;
    double dis;
    int data;

    public:
    Armor():dis(0.0),data(-1){}
    Armor(const cv::Mat&rect,const cv::Mat&tect,double dis,int data=-1)
        :rvec(rect),tvec(tvec),dis(dis),data(data){}
    
    virtual~Armor(){}
    cv::Mat getRvec()const{return rvec;}
    cv::Mat getTvec()const{return tvec;}
    double getDis()const{return dis;}//获取
    //int getData()const{return data;}

    void setRvec(const cv::Mat&r){rvec=r;}
    void setTvec(const cv::Mat&t){tvec=t;}
    void setDis(double d){dis=d;}//设置
    //void setData(int data){data=da;}
};

class Armor1:public Armor{
    public:
    Armor1(){}
    Armor1(const cv::Mat& rvec,const cv::Mat& tvec,double dis)
        :Armor(rvec,tvec,dis){}
};

class Armor2:public Armor{
    public:
    Armor2(){}
    Armor2(const cv::Mat& rvec,const cv::Mat& tvec,double dis)
        :Armor(rvec,tvec,dis){}
};

class Armor3:public Armor{
    public:
    Armor3(){}
    Armor3(const cv::Mat& rvec,const cv::Mat& tvec,double dis)
        :Armor(rvec,tvec,dis){}
};

class Armor4:public Armor{
    public:
    Armor4(){}
    Armor4(const cv::Mat& rvec,const cv::Mat& tvec,double dis)
        :Armor(rvec,tvec,dis){}
};

class Armor5:public Armor{
    public:
    Armor5(){}
    Armor5(const cv::Mat& rvec,const cv::Mat& tvec,double dis)
        :Armor(rvec,tvec,dis){}
};

bool trainDigitRecognizer(const std::string& trainingDataPath,const std::string& model_Path);
//训练数字识别模型
bool loadDigitRecognizer(const std::string& model_Path,std::vector<cv::Mat>& templates,std::vector<int>& labels);
//加载数字识别模型
int recognizeDigit(const cv::Mat& digital_image,const std::vector<cv::Mat>& templates,const std::vector<int>& labels);
//识别数字
#endif //结束/home/wgr/advanced/src/armor.h