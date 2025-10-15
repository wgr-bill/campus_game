#include"armor.h"
#include<opencv2/opencv.hpp>
#include<iostream>
#include<vector>
#include<string>
#include<dirent.h> //读取
#include<fstream> //模型相关
using namespace std;
using namespace cv;
bool trainDigitRecognizer(const std::string& trainingDataPath,const std::string& model_Path){
    vector<Mat> digit_templates;
    vector<int> digit_labels; //0-5
    for(int digit=0;digit<=5;digit++){
        string folder_path=trainingDataPath+"/"+to_string(digit);//创建路径
        DIR*dir=opendir(folder_path.c_str());//读取
        if (!dir) {
            cerr << "错误: 无法打开目录 " << folder_path << endl;
            continue; 
        }

        struct dirent*entry;//创建目录结构体
        while((entry=readdir(dir))!=nullptr){//循环读取
            if(strcmp(entry->d_name,".")==0||strcmp(entry->d_name,"..")==0){
                continue;//跳过目录
            }

            string file_path=folder_path+"/"+string(entry->d_name);//创建文件路径(完整)

            Mat image=imread(file_path,IMREAD_GRAYSCALE);//读取图片
            Mat resized;
            resize(image,resized,Size(28,28));
            digit_templates.push_back(resized);
            digit_labels.push_back(digit);
        }
        closedir(dir);
    }

    ofstream file(model_Path,ios::binary);

    int template_count=digit_templates.size();//模板数量
    file.write(reinterpret_cast<char*>(&template_count),sizeof(template_count));//模板数量

    for(int i=0;i<template_count;i++){
        file.write(reinterpret_cast<char*>(&digit_labels[i]),sizeof(digit_labels[i]));
        for(int r=0;r<digit_templates[i].rows;r++) {
            for (int c=0; c<digit_templates[i].cols;c++) {
                uchar val= digit_templates[i].at<uchar>(r,c);
                file.write(reinterpret_cast<char*>(&val),sizeof(val));
            }
        }
    }
    file.close();
    return true;
}

bool loadDigitRecognizer(const std::string& model_Path,std::vector<cv::Mat>&templates,std::vector<int>&labels){
    ifstream file(model_Path,ios::binary);
    if(!file.is_open()){
        cerr << "错误: 无法打开模型文件 " << model_Path << endl;
        return false;
    }

    templates.clear();
    labels.clear();
    
    int template_count;// 读取模板数量
    file.read(reinterpret_cast<char*>(&template_count),sizeof(template_count));
    
    if (file.fail()){
        cerr<<"错误: 读取模型文件失败"<<endl;
        file.close();
        return false;
    }
    
    for (int i=0;i<template_count;i++){//读取每个模板和标签
        int label;
        file.read(reinterpret_cast<char*>(&label),sizeof(label));
        labels.push_back(label);
        
        Mat template_img(28,28,CV_8UC1);//创建模板图像
        for (int r = 0;r<template_img.rows;r++) {
            for (int c=0;c<template_img.cols;c++) {
                uchar val;
                file.read(reinterpret_cast<char*>(&val),sizeof(val));
                template_img.at<uchar>(r,c)=val;
            }
        }
        templates.push_back(template_img);
    }
    file.close();
    cout << "成功加载 " << template_count << " 个模板" << endl;
    return true;
}

int recognizeDigit(const cv::Mat&digital_image,const std::vector<cv::Mat>&templates,const std::vector<int>&labels) {
    if (templates.empty()){
        cerr << "错误: 没有加载模板数据!" << endl;
        return -1;
    }
    
    Mat resized_img;//预处理输入图像
    resize(digital_image, resized_img, Size(28, 28));
    
    
    Mat gray_img;//转换为灰度图
    if(resized_img.channels()==3){
        cvtColor(resized_img, gray_img, COLOR_BGR2GRAY);
    }else{
        gray_img=resized_img;
    }
    cv::imshow("gray_img",gray_img);
    double best_score = -1;//使用模板匹配进行识别
    int best_label = -1;
    
    for (size_t i=0;i<templates.size();i++) {
        Mat result;
        matchTemplate(gray_img,templates[i],result,TM_CCOEFF_NORMED);
        
        double max_val;
        minMaxLoc(result, nullptr, &max_val, nullptr, nullptr);
        
        if(max_val>best_score){
            best_score=max_val;
            best_label=labels[i];
        }
    }
    
    if(best_score > 0.5) {//避免误识别
        return best_label;
    }else{
        return -1;//识别置信度不足
    }
}