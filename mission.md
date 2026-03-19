1. 任务目标与地面真值 (Ground Truth)核心目标：构建一个机器学习系统，自动区分保护性行为（暗示恐惧和疼痛）与非保护性行为 。可选目标：分类具体的保护性行为类型或活动类型 。保护性行为定义：包括守护/僵硬（Guarding/Stiffness）、犹豫（Hesitation）、支撑/加固（Support/Bracing）、抖动（Jerky Motion）以及摩擦/刺激（Rubbing/Stimulation） 。2. 数据集构成受试者：包含 22 名健康受试者和 18 名患有慢性腰痛的患者 。传感器数据：运动捕捉 (MoCap)：通过 18 个惯性测量单元 (IMU) 获取 22 个身体关节的 X, Y, Z 坐标 。表面肌电图 (sEMG)：记录背部四个区域（左/右腰部副脊柱肌和左/右背部斜方肌）的肌肉活动 。包含的活动：单脚站立、前伸、坐立转换、站坐转换及弯腰 。3. 数据矩阵结构 (共 78 维)数据集通常以 .mat 文件格式提供，每一行代表一个时间步 ：列范围内容描述用途1 - 6622 个身体关节的 X, Y, Z 坐标 模型输入 67 - 70四个背部区域的 sEMG 肌肉活动数据 模型输入 71练习类型（如 1: 单脚站立, 3: 弯腰等） 地面真值 / 标签 72疼痛水平（0: 健康, 1: 低级, 2: 高级） 地面真值 / 标签 73合并的保护性行为标签（0: 非保护, 1: 保护） 主要分类目标 74 - 78具体保护性行为类型（如僵硬、犹豫等） 可选标签 4. 开发建议与注意事项文件名标识：前缀：C 代表健康受试者（Control），P 代表慢性疼痛患者（Patient） 。后缀：N 代表正常试验（Normal），D 代表困难试验（Difficult） 。验证方法：建议使用留一受试者交叉验证 (LOSO)。如果一个受试者有 N 和 D 两个文件，在测试时必须同时将这两个文件移出训练集 。输入限制：模型输入应仅限于前 70 列原始数据或基于这些数据计算出的特征，不应包含第 71-78 列的标签信息 。
我们再part2选择了emopain数据集，下面是这个part2的更加general的要求：
PART 2 section (up to 24 marks):

	SET the aim of the ARS and clarify what dataset you are using. Specify the type of data and labels.

	Implement (including optimization) the recognition model pipeline. This will be assessed on the basis of soundness of the

•	engineered features and rationale for such selection [up to 8 marks], 
•	fusion architectures selected and rationale for such approach [up to 12 marks] and 
•	metrics considered for assessment [up to 4 marks] 

with respect to the type of data and labels modelled. 

The focus of the model should be on the good fit between the algorithm/architecture used and the problem at hand: e.g. are the selected algorithm appropriate to capture the specific data/label relationship? do they fit the type of data and labels at hand? 

The optimization process will be assessed on the basis of the soundness of the protocol used to optimize the architecture (given the data and labels) and to optimize the set of input features. 

The assessment will consider the soundness and thoroughness of the suggested evaluations, metrics (general metrics per each class + confusion matrices), generalization (e.g., to new data and/or to new people) considered. 

Make sure that the report includes a formal description of the input to the model. If engineered features are used, the formula for their computation should be provided. 

NOTE: No results of the modelling are expected. These will be reported and discussed in the individual report.
	

The report should include a bibliographic section with the papers used to justify the approach and referred to in the report. Citations to papers should clearly articulate how they have informed the approach rather than being simply cited.

Marking Criteria (Part 2): 24 Marks	Marks available
Soundness of the feature	Appropriateness of and justification for the features selected and of the optimization process	8 (up to 4 marks each)

Ability to consider and explore modality fusion approaches	Level of exploration of modality fusion and their analysis (low, middle, late). This requires the implementation of three different ML architectures for the comparison of their performances.  	12 (up to 4 marks for each level analysed)

Soundness and comprehensiveness of the evaluation process	Appropriate use of metrics and other measures to understand the meaning of the results. The metrics used should consider: (i) how balanced the data are, (ii) the classes of interest and (iii) their misclassification (e.g., confusion matrices if appropriate) 	4 marks 
