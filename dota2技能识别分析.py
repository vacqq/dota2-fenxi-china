import tkinter as tk
import tkinter.messagebox
import os
from tkinter import messagebox, ttk, Scrollbar, BOTH, END, CENTER, W
import time
import cv2
import numpy as np
import tensorflow as tf
from PIL import ImageGrab, Image
import io

# ===================== 预处理：消除TensorFlow警告 =====================
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# ===================== 全局配置 =====================
PRIMARY_COLOR = "#2E86AB"  # 主色调（蓝绿色）
SECONDARY_COLOR = "#A23B72"  # 辅助色（玫红）
BG_COLOR = "#F7F9FC"  # 背景色
TEXT_COLOR = "#2C3E50"  # 文字色
LIGHT_GRAY = "#E8ECEF"  # 浅灰色（分割线/边框）

# 全局变量初始化
openCode = 1
isShow = 0
urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6 = None, None, None, None, None, None
urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12 = None, None, None, None, None, None
table, table1 = None, None

# 配置参数
MODEL_PATH = "dota2_hero_model.h5"  # 训练好的模型路径
CLASS_INDICES_PATH = "英雄类别映射文件.txt"  # 英雄类别映射文件
TARGET_SIZE = (64, 64)
ANNOTATED_IMAGE_SAVE_PATH = "识别位置标注图.png"  # 标注后的图片保存路径
COORDS_TXT_PATH = "坐标位置.txt"  # 坐标配置文件路径

# 读取开发者模式配置
try:
    with open("开发者模式.txt", "r", encoding="utf-8") as f:
        lines = f.readlines()
        isShow = lines[0].strip()
    print("是否启用开发者模式:", isShow)
except FileNotFoundError:
    messagebox.warning("提示", "未找到开发者模式.txt，默认关闭开发者模式")
    isShow = "0"


# ===================== 核心功能函数 =====================
def load_avatar_coords_from_txt(txt_path):
    """
    从TXT文件读取英雄头像坐标（增强容错：支持空行、行内空格、中英文逗号）
    """
    coords = []
    # 检查文件是否存在，不存在则生成示例文件并提示
    if not os.path.exists(txt_path):
        example_coords = [
            "619,342,679,389", "610,407,674,456", "600,476,665,528",
            "583,590,651,646", "572,669,643,730", "560,754,632,818",
            "1239,342,1300,389", "1246,407,1309,456", "1255,475,1319,526",
            "1269,590,1336,647", "1278,669,1348,730", "1288,754,1360,818"
        ]
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(example_coords))
        messagebox.showwarning("提示",
                               f"未找到坐标配置文件{txt_path}，已生成1920*1080基准示例文件！\n"
                               "请根据你的分辨率修改该文件中的坐标后重新运行程序。")

    # 读取坐标文件
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    valid_lines = []
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        valid_lines.append((idx + 1, line))

    # 解析有效行
    for line_num, line in valid_lines:
        try:
            parts = [p.strip() for p in line.replace("，", ",").split(",") if p.strip()]
            if len(parts) != 4:
                raise ValueError(f"拆分后得到{len(parts)}个值（需4个）")
            x1, y1, x2, y2 = map(int, parts)
            coords.append((x1, y1, x2, y2))
        except ValueError as e:
            messagebox.showerror("坐标解析错误",
                                 f"第{line_num}行格式错误：{str(e)}！\n"
                                 "正确格式：每行4个数字，用逗号分隔（如：619,342,679,389）")
            os._exit(1)

    # 校验坐标数量
    if len(coords) != 12:
        messagebox.showerror("坐标数量错误",
                             f"坐标文件中仅读取到{len(coords)}个有效坐标！\n"
                             "必须准确填写12个英雄头像的坐标（每行1个，可包含空行）。")
        os._exit(1)

    return coords


# 初始化加载坐标
AVATAR_COORDS = load_avatar_coords_from_txt(COORDS_TXT_PATH)

# 加载模型和类别映射
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    messagebox.showerror("模型加载错误", f"加载模型失败：{str(e)}\n请确认dota2_hero_model.h5文件存在")
    os._exit(1)

idx_to_hero = {}
try:
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            hero, idx = line.strip().split("\t")
            idx_to_hero[int(idx)] = hero
except FileNotFoundError:
    messagebox.showerror("文件错误", f"未找到英雄类别映射文件：{CLASS_INDICES_PATH}")
    os._exit(1)


def callbackClose():
    """关闭窗口时强制退出程序"""
    os._exit(0)


def clear_tableList():
    """清空两个Treeview表格的所有数据"""
    if table:
        for name in table.get_children():
            table.delete(name)
    if table1:
        for name in table1.get_children():
            table1.delete(name)


def annotate_avatar_positions(img):
    """在图片上标注12个英雄识别位置并保存"""
    annotated_img = img.copy()
    for idx, (x1, y1, x2, y2) in enumerate(AVATAR_COORDS, 1):
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(annotated_img, str(idx), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 3)
        cv2.putText(annotated_img, str(idx), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 1)

    cv2.imwrite(ANNOTATED_IMAGE_SAVE_PATH, annotated_img)
    print(f"✅ 识别位置标注图已保存到：{os.path.abspath(ANNOTATED_IMAGE_SAVE_PATH)}")
    cv2.imshow("识别位置标注（按任意键关闭）", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return annotated_img


def recognize_heroes_from_image(img):
    """从图片中识别12个英雄"""
    if img is None:
        raise ValueError("图片数据为空")

    avatars = []
    for (x1, y1, x2, y2) in AVATAR_COORDS:
        h, w = img.shape[:2]
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))

        avatar = img[y1:y2, x1:x2]
        avatar = cv2.resize(avatar, TARGET_SIZE)
        avatar = avatar / 255.0
        avatars.append(avatar)

    avatars = np.array(avatars)
    predictions = model.predict(avatars, verbose=0)

    hero_names = []
    for pred in predictions:
        pred_idx = np.argmax(pred)
        hero_name = idx_to_hero.get(pred_idx, "未知英雄")
        hero_names.append(hero_name)

    return hero_names


def forHeroName(name1, name2, content, shenglv, heroName):
    """匹配英雄名，符合条件则插入技能推荐到表格"""
    if name1 == heroName:
        heroes = [urlValue.get().strip(), urlValue2.get().strip(), urlValue3.get().strip(),
                  urlValue4.get().strip(), urlValue5.get().strip(), urlValue6.get().strip(),
                  urlValue7.get().strip(), urlValue8.get().strip(), urlValue9.get().strip(),
                  urlValue10.get().strip(), urlValue11.get().strip(), urlValue12.get().strip()]

        if name2 in heroes:
            table.insert('', END, values=[shenglv, name1 + "，" + name2 + "，" + content])


# ===================== 交互增强函数 =====================
def show_loading(message="处理中，请稍候..."):
    """显示加载提示框"""
    loading_window = tk.Toplevel(window)
    loading_window.title("提示")
    loading_window.geometry("200x80")
    loading_window.resizable(False, False)
    loading_window.transient(window)
    loading_window.grab_set()

    tk.Label(loading_window, text=message, font=("微软雅黑", 10)).pack(expand=True)
    loading_window.update()
    return loading_window


def close_loading(loading_window):
    """关闭加载提示框"""
    loading_window.grab_release()
    loading_window.destroy()


def update_status(text, status_label):
    """更新状态栏文字"""
    status_label.config(text=text)
    window.update()


def shibie_enhanced(status_label):
    """增强版一键识别（带加载提示+结果反馈）"""
    update_status("正在读取剪贴板图片...", status_label)
    loading_win = show_loading("正在识别英雄，请稍候...")

    try:
        # 从剪贴板获取截图
        clip_image = ImageGrab.grabclipboard()
        if not isinstance(clip_image, Image.Image):
            raise ValueError("剪贴板中没有图片，请先按PrintScreen键截图")

        # 转换为OpenCV格式
        img = cv2.cvtColor(np.array(clip_image), cv2.COLOR_RGB2BGR)
        update_status("正在标注识别位置...", status_label)

        # 开发者模式：标注位置
        if isShow == "1":
            annotate_avatar_positions(img)

        # 识别英雄
        update_status("正在识别英雄...", status_label)
        hero_list = recognize_heroes_from_image(img)

        # 填充输入框
        entries = [urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6,
                   urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12]
        for entry, hero in zip(entries, hero_list):
            entry.delete(0, tk.END)
            entry.insert(0, hero)

        # 自动分析
        update_status("正在分析技能搭配...", status_label)
        start_enhanced(status_label)

        # 识别成功反馈
        close_loading(loading_win)
        update_status("识别完成", status_label)

    except Exception as e:
        close_loading(loading_win)
        update_status("识别失败", status_label)
        messagebox.showerror("错误", f"识别失败：{str(e)}")


def start_enhanced(status_label):
    """增强版手动分析（带输入检查+结果提示）"""
    # 清空表格
    clear_tableList()

    # 检查输入
    hero_values = [entry.get().strip() for entry in
                   [urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6,
                    urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12]]

    if not any(hero_values):
        messagebox.warning("提示", "请先输入至少一个英雄名称！")
        return

    update_status("正在分析技能搭配...", status_label)

    try:
        # 读取技能搭配文件
        with open(r'技能搭配文件.txt', 'r', encoding='utf8') as f:
            for line in f.readlines():
                line1 = line.strip()
                if line1:
                    parts = line1.split('=')
                    if len(parts) != 4:
                        continue
                    name1, name2, content, shenglv = parts
                    for hero in hero_values:
                        forHeroName(name1, name2, content, shenglv, hero)

        # 加载胜率数据
        shenglvShow_enhanced()

        update_status("分析完成", status_label)

    except FileNotFoundError:
        update_status("文件缺失", status_label)
        messagebox.showerror("错误", "未找到技能搭配文件.txt，请确认文件存在！")
    except Exception as e:
        update_status("分析失败", status_label)
        messagebox.showerror("错误", f"分析失败：{str(e)}")


def shenglvShow_enhanced():
    """增强版胜率展示（带数据统计）"""
    hero_values = [entry.get().strip() for entry in
                   [urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6,
                    urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12]]

    try:
        count = 0
        with open(r'模型技能胜率统计.txt', 'r', encoding='utf8') as f:
            for line in f.readlines():
                line1 = line.strip('\n')
                if line1:
                    parts = line1.split('=')
                    if len(parts) != 4:
                        continue
                    paiming, name, shenglv, yingxiong = parts
                    for hero in hero_values:
                        if hero == yingxiong:
                            table1.insert('', tk.END, values=[paiming, name, shenglv])
                            count += 1

        if count == 0:
            messagebox.showinfo("提示", "未找到匹配的胜率数据！")

    except FileNotFoundError:
        messagebox.showerror("错误", "未找到模型技能胜率统计.txt，请确认文件存在！")


# ===================== UI美化组件 =====================
class RoundedFrame(tk.Frame):
    """圆角框架组件"""

    def __init__(self, parent, corner_radius=10, **kwargs):
        tk.Frame.__init__(self, parent, bg=BG_COLOR, **kwargs)
        self.corner_radius = corner_radius

    def update(self):
        self.configure(bg=self.master["bg"])
        super().update()


def setup_modern_style(window):
    """配置现代风格的UI样式"""
    style = ttk.Style(window)
    style.theme_use("clam")

    # 全局配置
    window.configure(bg=BG_COLOR)
    window.option_add("*Font", "微软雅黑 9")
    window.option_add("*Foreground", TEXT_COLOR)

    # 按钮样式
    style.configure("Modern.TButton",
                    font=("微软雅黑", 10, "bold"),
                    padding=(15, 8),
                    background=PRIMARY_COLOR,
                    foreground="white",
                    borderwidth=0,
                    relief="flat")
    style.map("Modern.TButton",
              background=[("active", SECONDARY_COLOR), ("disabled", LIGHT_GRAY)],
              foreground=[("disabled", "#999999")])

    # 输入框样式
    style.configure("Modern.TEntry",
                    font=("微软雅黑", 9),
                    padding=8,
                    relief="solid",
                    borderwidth=1,
                    fieldbackground="white",
                    foreground=TEXT_COLOR)

    # 标签框架样式
    style.configure("Modern.TLabelframe",
                    font=("微软雅黑", 10, "bold"),
                    background=BG_COLOR,
                    foreground=PRIMARY_COLOR,
                    borderwidth=1,
                    relief="solid")
    style.configure("Modern.TLabelframe.Label",
                    font=("微软雅黑", 10, "bold"),
                    foreground=PRIMARY_COLOR,
                    background=BG_COLOR)

    # 表格样式 - 减小行高提升空间利用率
    style.configure("Modern.Treeview",
                    font=("微软雅黑", 8),  # 小幅缩小字体
                    rowheight=20,  # 行高从25降至20，可显示更多行
                    background="white",
                    foreground=TEXT_COLOR,
                    fieldbackground="white",
                    borderwidth=1,
                    relief="solid")
    style.configure("Modern.Treeview.Heading",
                    font=("微软雅黑", 9, "bold"),
                    background=PRIMARY_COLOR,
                    foreground="white",
                    relief="flat",
                    padding=8)
    style.map("Modern.Treeview.Heading",
              background=[("active", SECONDARY_COLOR)])
    style.map("Modern.Treeview",
              background=[("selected", LIGHT_GRAY)],
              foreground=[("selected", TEXT_COLOR)])


def setup_layout(window, status_label):
    """配置响应式布局 - 重点优化表格显示空间"""
    # 1. 顶部标题栏
    title_frame = RoundedFrame(window, corner_radius=0, height=60)
    title_frame.pack(fill=tk.X, pady=(10, 10), padx=10)  # 减小底部间距
    title_frame.update()

    title_label = tk.Label(title_frame,
                           text="DOTA2 OMG选技辅助工具",
                           font=("微软雅黑", 16, "bold"),
                           bg=title_frame["bg"],
                           fg=PRIMARY_COLOR)
    title_label.pack(expand=True, fill=tk.BOTH, pady=10)

    # 2. 英雄输入区 - 减小底部间距
    input_container = tk.Frame(window, bg=BG_COLOR)
    input_container.pack(fill=tk.X, padx=10, pady=(0, 8))

    # 左侧英雄输入框（1-6）
    left_input_frame = ttk.LabelFrame(input_container, text="天辉英雄 (1-6)", style="Modern.TLabelframe")
    left_input_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

    hero_labels = ["英雄1", "英雄2", "英雄3", "英雄4", "英雄5", "英雄6"]
    hero_entries = []
    for i, label_text in enumerate(hero_labels):
        tk.Label(left_input_frame, text=label_text, bg=BG_COLOR, width=8).grid(
            row=i, column=0, padx=5, pady=2, sticky=tk.W)  # 减小行间距
        entry = ttk.Entry(left_input_frame, style="Modern.TEntry", width=15)
        entry.grid(row=i, column=1, padx=5, pady=2, sticky=tk.W)  # 减小行间距
        hero_entries.append(entry)

    # 右侧英雄输入框（7-12）
    right_input_frame = ttk.LabelFrame(input_container, text="夜魇英雄 (7-12)", style="Modern.TLabelframe")
    right_input_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))

    hero_labels2 = ["英雄7", "英雄8", "英雄9", "英雄10", "英雄11", "英雄12"]
    for i, label_text in enumerate(hero_labels2):
        tk.Label(right_input_frame, text=label_text, bg=BG_COLOR, width=8).grid(
            row=i, column=0, padx=5, pady=2, sticky=tk.W)  # 减小行间距
        entry = ttk.Entry(right_input_frame, style="Modern.TEntry", width=15)
        entry.grid(row=i, column=1, padx=5, pady=2, sticky=tk.W)  # 减小行间距
        hero_entries.append(entry)

    # 全局变量关联输入框
    global urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6
    global urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12
    (urlValue, urlValue2, urlValue3, urlValue4, urlValue5, urlValue6,
     urlValue7, urlValue8, urlValue9, urlValue10, urlValue11, urlValue12) = hero_entries

    # 3. 操作按钮区 - 减小间距
    btn_frame = tk.Frame(window, bg=BG_COLOR)
    btn_frame.pack(fill=tk.X, padx=10, pady=(0, 8))

    b1 = ttk.Button(btn_frame, text="一键识别", style="Modern.TButton",
                    command=lambda: shibie_enhanced(status_label))
    b1.pack(side=tk.LEFT, expand=True, padx=(150, 8))  # 减小左右间距

    b2 = ttk.Button(btn_frame, text="手动分析", style="Modern.TButton",
                    command=lambda: start_enhanced(status_label))
    b2.pack(side=tk.LEFT, expand=True, padx=(8, 150))  # 减小左右间距

    # 4. 结果展示区 - 最大化可用空间
    result_frame = tk.Frame(window, bg=BG_COLOR)
    # 关键修改：fill=BOTH + expand=True 让结果区占满所有剩余空间
    result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

    # 左侧技能推荐表格
    left_table_frame = ttk.LabelFrame(result_frame, text="技能搭配推荐", style="Modern.TLabelframe")
    # 关键修改：权重设为2，让推荐表占更多空间（可选）
    left_table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4), ipady=5)

    # 右侧胜率统计表格 - 重点优化
    right_table_frame = ttk.LabelFrame(result_frame, text="技能胜率排名", style="Modern.TLabelframe")
    # 关键修改：expand=True 让胜率表格占满右侧空间，权重设为1.5
    right_table_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0), ipady=5)

    # 初始化表格
    setup_tables(left_table_frame, right_table_frame)


def setup_tables(left_parent, right_parent):
    """初始化表格组件 - 重点提升胜率表格显示行数"""
    global table, table1

    # 左侧技能推荐表 - 高度提升至25行
    xscroll = Scrollbar(left_parent, orient=tk.HORIZONTAL)
    yscroll = Scrollbar(left_parent, orient=tk.VERTICAL)

    columns = ['胜率', '技能推荐']
    table = ttk.Treeview(
        master=left_parent,
        height=25,  # 从15行提升至25行
        columns=columns,
        show='headings',
        style="Modern.Treeview",
        xscrollcommand=xscroll.set,
        yscrollcommand=yscroll.set,
    )
    table.heading("胜率", text="胜率", anchor=tk.CENTER)
    table.column("胜率", width=70, minwidth=70, anchor=tk.CENTER)  # 减小列宽
    table.heading("技能推荐", text="技能推荐", anchor=tk.CENTER)
    table.column("技能推荐", width=180, minwidth=180, anchor=tk.W, stretch=tk.YES)  # 允许列拉伸

    xscroll.config(command=table.xview)
    xscroll.pack(side=tk.BOTTOM, fill=tk.X)
    yscroll.config(command=table.yview)
    yscroll.pack(side=tk.RIGHT, fill=tk.Y)
    table.pack(fill=tk.BOTH, expand=True)

    # 右侧胜率排名表 - 核心优化：高度提升至28行，支持自适应列宽
    xscroll1 = Scrollbar(right_parent, orient=tk.HORIZONTAL)
    yscroll1 = Scrollbar(right_parent, orient=tk.VERTICAL)

    columns1 = ['排名', '技能名称', '胜率']
    table1 = ttk.Treeview(
        master=right_parent,
        height=28,  # 从15行大幅提升至28行，单屏可显示更多数据
        columns=columns1,
        show='headings',
        style="Modern.Treeview",
        xscrollcommand=xscroll1.set,
        yscrollcommand=yscroll1.set,
    )
    table1.heading("排名", text="排名", anchor=tk.CENTER)
    table1.column("排名", width=60, minwidth=60, anchor=tk.CENTER)  # 减小列宽
    table1.heading("技能名称", text="技能名称", anchor=tk.CENTER)
    table1.column("技能名称", width=100, minwidth=100, anchor=tk.W, stretch=tk.YES)  # 允许列拉伸
    table1.heading("胜率", text="胜率", anchor=tk.CENTER)
    table1.column("胜率", width=60, minwidth=60, anchor=tk.CENTER)  # 减小列宽

    xscroll1.config(command=table1.xview)
    xscroll1.pack(side=tk.BOTTOM, fill=tk.X)
    yscroll1.config(command=table1.yview)
    yscroll1.pack(side=tk.RIGHT, fill=tk.Y)
    table1.pack(fill=tk.BOTH, expand=True)


def setup_status_bar(window):
    """设置底部状态栏"""
    status_frame = tk.Frame(window, bg=PRIMARY_COLOR, height=30)
    status_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=(8, 10))

    # 状态标签
    status_label = tk.Label(status_frame, text="就绪", bg=PRIMARY_COLOR, fg="white", font=("微软雅黑", 9))
    status_label.pack(side=tk.LEFT, padx=15)

    # 版本信息
    version_label = tk.Label(status_frame, text="版本 V2.0", bg=PRIMARY_COLOR, fg="white", font=("微软雅黑", 9))
    version_label.pack(side=tk.RIGHT, padx=15)

    return status_label


# ===================== 主程序入口 =====================
if __name__ == "__main__":
    # 初始化窗口
    window = tk.Tk()
    window.title("卓怡娱乐-OMG选技辅助工具V2.0")
    window.geometry("1100x850")  # 增大默认窗口尺寸
    window.resizable(width=True, height=True)  # 关键：开启窗口缩放功能
    window.minsize(900, 700)  # 提高最小窗口尺寸，保证表格显示空间

    # 设置状态栏
    status_label = setup_status_bar(window)

    # 配置现代样式
    setup_modern_style(window)

    # 配置布局
    setup_layout(window, status_label)

    # 窗口关闭事件
    window.protocol("WM_DELETE_WINDOW", callbackClose)

    # 更新初始状态
    update_status("就绪", status_label)

    # 启动主循环
    window.mainloop()