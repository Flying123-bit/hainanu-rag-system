# 海南大学课程知识库RAG实验项目

本文件夹已经整合了“基于混合检索与动态知识更新的课程知识库RAG系统设计与实现”实验所需的代码、知识库资料和索引生成方式。

## 文件结构

```text
course_rag_experiment/
  advanced_course_rag_system.py   # 项目入口
  course_rag/                     # RAG系统源码
  course_knowledge/               # 海南大学知识库资料：校情、招生、学院、科研、师资、国际合作、校园服务
  course_rag.sqlite               # 本地运行时生成的SQLite知识库
  PROJECT_COMPLEXITY.md           # 项目复杂度和论文亮点说明
  run_chat_offline.bat            # 一键启动离线聊天
  run_web_dashboard.bat           # 一键启动Web可视化控制台
  run_audit.bat                   # 一键查看检索审计效果
  reindex_knowledge.bat           # 重新索引知识库资料
```

## 最常用运行方式

如果是首次从 GitHub 下载项目，先双击 `reindex_knowledge.bat` 生成本地 `course_rag.sqlite` 索引，再启动聊天或 Web 控制台。

双击 `run_chat_offline.bat`，或者在终端运行：

```bat
cd /d 项目所在目录\course_rag_experiment
chcp 65001
python -X utf8 advanced_course_rag_system.py --llm offline chat
```

出现 `你问>` 后输入问题，例如：

```text
介绍一下海南大学
海南大学2026年招生计划在哪里查询？
海南大学本科录取规则是什么？
海南大学分数线
湖北省
```

聊天模式支持会话记忆。比如先问“海南大学分数线”，下一轮只输入“湖北省”，系统会自动理解为“海南大学在湖北省录取分数线”。输入 `/memory` 可以查看当前记忆，输入 `/clear` 可以清空上下文。

系统支持三项增强：

- 智能追问：如果只问“海南大学分数线”，系统会先追问省份、科类/选科、专业或专业组。
- 用户画像记忆：会记住高考生/考研生/本科生身份，以及省份、科类/选科、关注专业和校区。
- 资料可信度分级：引用来源会标注“官网信息-最高可信”“招生网/研究生院-高可信”“公开排名/第三方平台-参考可信”“推测性回答-低可信”等等级。

## 检索审计模式

检索审计模式会展示查询规划、证据审计和检索链路，适合截图放进论文或答辩：

```bat
python -X utf8 advanced_course_rag_system.py --llm offline audit "海南大学分数线应该怎样查询？"
```

## Web可视化控制台

运行下面命令后，在浏览器打开 `http://127.0.0.1:8765/`：

```bat
python -X utf8 advanced_course_rag_system.py --llm offline serve
```

Web控制台会展示聊天回答、会话记忆、查询规划、BM25关键词分数、向量语义分数、融合分数、重排序分数、引用可信度、知识库文档统计和动态索引入口，适合答辩演示“混合检索”和“动态知识更新”。

## 重新索引知识库

如果你修改或新增了 `course_knowledge\hainan_university` 里面的资料，运行：

```bat
python -X utf8 advanced_course_rag_system.py --llm offline index course_knowledge\hainan_university --delete-missing
```

或者双击 `reindex_knowledge.bat`。

当前知识库已扩展到 101 篇资料、837 个知识片段，覆盖海南大学官网简介、2026官方校情数据、历史沿革、数字海大、教学单位、书院体系、科研机构、师资队伍、国际合作、本科招生网、招生咨询方式、历年分数查询、专业方向图谱、研究生招生流程、学生工作部、本科生院、就业资讯网、图书馆入口、校园服务、交通周边和学生生活场景等主题。

## 接入DeepSeek

先设置 API Key：

```bat
set DEEPSEEK_API_KEY=你的key
python -X utf8 advanced_course_rag_system.py chat
```

如果不想调用外部API，就继续使用 `--llm offline`。
