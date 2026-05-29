from graphviz import Digraph

# 初始化画布，设置从上到下的布局和中文字体
dot = Digraph(name="Tech_Route", format="png")
dot.attr(rankdir='TB', dpi='300') # 设置300 DPI的高清分辨率

# 统一定义蓝底实线框的样式（对应正常步骤）
dot.attr('node', shape='rect', style='filled,bold', color='#2b78e4', fillcolor='#f4f9fc', fontname='Microsoft YaHei', fontcolor='#333333', margin='0.3')
dot.attr('edge', fontname='Microsoft YaHei', fontsize='10', color='#666666')

# 定义核心节点
dot.node('Agent', '多智能体节点\n(异构数据源)')
dot.node('Step1', '第一步：安全准入控制\n(CP-ABE 与 自适应稀疏)')
dot.node('Step2', '第二步：自私行为识别\n(因果推断 IPW补偿)')
dot.node('Step3', '第三步：恶意行为识别\n(深层自编码器重构)')
dot.node('Agg', '安全聚合节点')

# 定义绿底实线框的样式（对应最终结果）
dot.attr('node', color='#4caf50', fillcolor='#f4fbf4')
dot.node('Fail', '标记异常 -> 实时拦截')
dot.node('Success', '完成模型更新 (任务闭环)')

# 绘制带有中文标签的连线
dot.edge('Agent', 'Step1', label=' 1. 提交接入请求与属性凭证 ')
dot.edge('Agent', 'Step2', label=' 2. 上传稀疏参数 uit ', style='dashed')

dot.edge('Step1', 'Step2', label=' 验证通过 (建立连接) ')
dot.edge('Step1', 'Fail', label=' 验证失败 (非法接入) ')

dot.edge('Step2', 'Step3', label=' 真实努力度达标 ')
dot.edge('Step2', 'Fail', label=' 努力度极低 (判定自私) ')

dot.edge('Step3', 'Agg', label=' 验证通过 (结构正常) ')
dot.edge('Step3', 'Fail', label=' 重构误差极大 (判定恶意) ')

dot.edge('Agg', 'Success', label=' 同步安全聚合结果 ', style='dashed')
dot.edge('Fail', 'Agent', label=' 阻断节点并重启流程 ', style='dashed')

# 在本地直接生成并打开图片
dot.render('Tech_Route_Diagram', view=True)
print("图片已成功生成！")