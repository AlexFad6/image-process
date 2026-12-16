# Python 图像处理工具

## 用户运行

从右侧Release下载[image-process](https://github.com/AlexFad6/image-process/releases/latest)最新发行版即可运行。

## 快捷键
- 左键长按拖动图片
- 滚轮缩放图片

## 视频运动分割

从主窗口的“视频运动分割”入口打开独立的视频处理窗口。支持常见 MP4、AVI、MOV、MKV、WebM 等输入容器（具体取决于视频编码和 OpenCV 解码后端），可同步查看原视频与帧差结果，调节帧间隔、二值阈值、形态学操作和播放速率。帧差间隔支持 1 至 600 帧；有符号差图将零差映射为中灰，便于观察亮度变化方向。使用“保存视频”可按当前处理参数导出整段视频，输出格式支持 MP4 和 AVI。

## 开发者
Windows PowerShell（建议 Python 3.10+）：

```powershell
python -m pip install -r requirements.txt
python main.py
```

### 多语言翻译

翻译源文件位于 `translations/`。安装 PySide6 后运行：

```powershell
python update_translations.py
```

该脚本使用 `pyside6-lupdate`（或 `pylupdate6`）提取字符串，并使用
`pyside6-lrelease` 将 `.ts` 编译为运行时加载的 `.qm` 文件。