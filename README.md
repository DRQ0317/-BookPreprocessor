# BookPreprocessor

Windows 11 本地离线扫描书籍预处理器。逐页 OCR 后生成 TXT、原 PDF、逐页 OCR JSONL、业务元数据以及质量/manifest 报告。任务身份由完整 PDF SHA256 与 OCR 配置哈希共同决定，页缓存和 SQLite WAL 支持断点续跑。

## 安装与运行

推荐 Python 3.12；当前兼容范围为 3.10–3.13。首次安装 RapidOCR wheel 与内置模型：

```powershell
python -m pip install -e ".[gui,dev]"
book-preprocessor preflight "book.pdf"
book-preprocessor run "book.pdf" --title "规范书名" --confirm-metadata
book-preprocessor-gui
```

正式任务必须显式 `--confirm-metadata`。默认值为 `BOOK / L3 / INTERNAL`；密级只允许 `PUBLIC / INTERNAL / RESTRICTED`。`--trial-pages 5` 只建立可恢复缓存，绝不会导出正式包。

真实 OCR 进度来自已原子持久化的唯一页终态；缓存恢复页立即计入。ETA 在前三页显示估算中，之后按当前任务实际吞吐计算。SQLite 仅由协调器写入，OCR 引擎不写数据库和最终 JSONL。

正式导出前会执行版本化的 `hcm-rag-bookchunker-pagealigner-v1` 门禁：使用与 HCM-RAG 相同的书籍 Parent/Child 切分参数和顺序页面对齐算法，要求 Child 的 PDF 物理页覆盖率为 100%。JSONL 的 `text` 是与 TXT 同源的页级对齐文本；未经清理的 OCR 全文保存在 `raw_text`，原始行及坐标继续保存在 `lines`，便于审计且无需重新 OCR。

## 验证

```powershell
pytest
ruff check .
mypy
pyinstaller packaging/BookPreprocessor.spec --noconfirm
```

第一版限制：桌面 UI 已接入真实后台进度，但暂停/取消及问题页旋转重试尚未接入界面；核心流水线当前按单协调线程逐页运行，以控制 200 DPI 页面峰值内存。
