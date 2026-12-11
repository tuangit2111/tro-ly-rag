import { useState, type FormEvent, type ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { BookOpen, ChartNoAxesCombined, Check, CircleHelp, Clock3, Database, FileText, Gauge, Layers3, LibraryBig, Search, ShieldCheck, Sparkles } from 'lucide-react';
import { Link, Route, Router as WouterRouter, Switch, useLocation } from 'wouter';
import { useGetRagEvaluation, useGetRagStats, useHealthCheck, useQueryRag } from '@workspace/api-client-react';
import type { RagQueryInput } from '@workspace/api-client-react';
import { ErrorBoundary } from '@/components/error-boundary';
import { Toaster } from '@/components/ui/toaster';
import { TooltipProvider } from '@/components/ui/tooltip';
import NotFound from '@/pages/not-found';

const queryClient = new QueryClient();

const navItems = [
  { href: '/', label: 'Đặt câu hỏi', icon: Search },
  { href: '/evaluation', label: 'Đánh giá truy xuất', icon: ChartNoAxesCombined },
  { href: '/sources', label: 'Nguồn học liệu', icon: LibraryBig },
];

function AppShell({ children }: { children: ReactNode }) {
  const [location] = useLocation();
  const health = useHealthCheck();
  const healthy = health.data?.status?.toLowerCase() === 'ok' || health.data?.status?.toLowerCase() === 'healthy';
  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Điều hướng chính">
        <Link href="/" className="brand" data-testid="link-brand">
          <span className="brand-mark"><BookOpen size={19} strokeWidth={1.8} /></span>
          <span><span className="brand-name">Study RAG</span><span className="brand-caption">Bạn học có dẫn nguồn</span></span>
        </Link>
        <p className="sidebar-label">Không gian học tập</p>
        <nav className="nav-list">
          {navItems.map(({ href, label, icon: Icon }) => (
            <Link key={href} href={href} className={`nav-link ${location === href ? 'active' : ''}`} aria-current={location === href ? 'page' : undefined} data-testid={`link-nav-${href === '/' ? 'ask' : href.slice(1)}`}>
              <span className="nav-icon"><Icon size={17} strokeWidth={1.8} /></span>{label}
            </Link>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="corpus-mini"><span className="corpus-dot" />Kho học liệu</div>
          <p className="corpus-note">Hai giáo trình · câu trả lời có căn cứ</p>
        </div>
      </aside>
      <main className="main-area">
        <header className="topbar">
          <span className="crumb">HỌC LIỆU / <strong style={{ color: 'hsl(var(--foreground))' }}>{location === '/evaluation' ? 'ĐÁNH GIÁ' : location === '/sources' ? 'NGUỒN SÁCH' : 'HỎI ĐÁP'}</strong></span>
          <span className="top-status" data-testid="status-api">
            <span className="status-light" style={{ background: health.isError ? 'hsl(var(--destructive))' : health.isLoading ? 'hsl(var(--accent))' : healthy ? '#628e71' : '#c2a45d' }} />
            {health.isLoading ? 'ĐANG KẾT NỐI' : health.isError ? 'API CHƯA SẴN SÀNG' : healthy ? 'HỆ THỐNG HOẠT ĐỘNG' : health.data?.status?.toUpperCase() ?? 'ĐÃ KẾT NỐI'}
          </span>
        </header>
        {children}
      </main>
    </div>
  );
}

function PageIntro({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return <div className="page-intro"><div className="eyebrow">{eyebrow}</div><h1 className="page-title">{title}</h1><p className="page-lede">{description}</p></div>;
}

const starterQuestions = [
  'So sánh AI, Machine Learning và Deep Learning.',
  'Overfitting là gì và xác thực chéo giúp phát hiện ra sao?',
  'K-nearest neighbor khác K-means ở điểm nào?',
];

function LoadingPanel({ lines = 3 }: { lines?: number }) {
  return <div className="panel" style={{ padding: 20 }} aria-label="Đang tải" data-testid="loading-state">
    <div className="loading-stack">{Array.from({ length: lines }, (_, i) => <div key={i} className="skeleton" style={{ height: i === 0 ? 16 : 12, width: `${i === 0 ? 48 : 72 + (i % 2) * 18}%` }} />)}</div>
  </div>;
}

function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return <div className="error-state" role="alert" data-testid="error-state"><span>{message}</span><button className="retry-link" onClick={onRetry} data-testid="button-retry">Thử lại</button></div>;
}

function AskPage() {
  const [question, setQuestion] = useState('');
  const [strategy, setStrategy] = useState<RagQueryInput['strategy']>('recursive');
  const [retrievalMode, setRetrievalMode] = useState<RagQueryInput['retrievalMode']>('hybrid');
  const [topK, setTopK] = useState(3);
  const mutation = useQueryRag();
  const response = mutation.data;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (question.trim().length < 3 || mutation.isPending) return;
    mutation.mutate({ data: { question: question.trim(), strategy, retrievalMode, topK } });
  }
  function retry() {
    if (question.trim().length >= 3) mutation.mutate({ data: { question: question.trim(), strategy, retrievalMode, topK } });
  }
  const errorMessage = mutation.error instanceof Error ? mutation.error.message : '';
  const displayError = errorMessage.includes('hết hạn mức')
    ? 'Gemini API đã hết hạn mức hoặc giới hạn tốc độ. Kiểm tra quota/billing và GEMINI_API_KEY để bật phần sinh câu trả lời.'
    : 'Chưa thể hoàn tất truy vấn. Kiểm tra kết nối hoặc cấu hình GEMINI_API_KEY rồi thử lại.';

  return <div className="page-wrap">
    <PageIntro eyebrow="Hỏi để hiểu · dẫn để kiểm chứng" title="Cùng gỡ rối giáo trình." description="Đặt câu hỏi bằng tiếng Việt. Study RAG tìm trong hai giáo trình được cung cấp và chỉ trả lời khi có đoạn trích làm căn cứ." />
    <div className="query-layout">
      <form className="panel query-panel" onSubmit={submit} data-testid="form-rag-query">
        <div className="panel-heading"><h2 className="panel-title">Bạn đang muốn hiểu điều gì?</h2><span className="panel-kicker">01 / CÂU HỎI</span></div>
        <div className="textarea-wrap">
          <textarea className="question-input" aria-label="Câu hỏi của bạn" placeholder="Ví dụ: Mô hình này giải thích hành vi tổ chức như thế nào?" value={question} onChange={(event) => setQuestion(event.target.value.slice(0, 2000))} minLength={3} maxLength={2000} required data-testid="input-question" />
          <span className="character-count">{question.length} / 2.000</span>
        </div>
        <div className="controls-row">
          <div className="fields">
            <label className="field"><span className="field-label">Cách chia đoạn</span><select className="select-control" value={strategy} onChange={(event) => setStrategy(event.target.value as RagQueryInput['strategy'])} data-testid="select-strategy"><option value="recursive">Theo cấu trúc</option><option value="fixed">Độ dài cố định</option></select></label>
            <label className="field"><span className="field-label">Kiểu truy xuất</span><select className="select-control" value={retrievalMode} onChange={(event) => setRetrievalMode(event.target.value as RagQueryInput['retrievalMode'])} data-testid="select-retrieval-mode"><option value="hybrid">Kết hợp</option><option value="semantic">Ngữ nghĩa</option></select></label>
            <label className="field"><span className="field-label">Số đoạn tối đa</span><select className="select-control" value={topK} onChange={(event) => setTopK(Number(event.target.value))} data-testid="select-top-k"><option value={1}>1 đoạn</option><option value={2}>2 đoạn</option><option value={3}>3 đoạn</option><option value={4}>4 đoạn</option><option value={5}>5 đoạn</option></select></label>
          </div>
          <button className="submit-btn" type="submit" disabled={mutation.isPending || question.trim().length < 3} data-testid="button-submit-query">
            {mutation.isPending ? <><span className="status-light" />Đang tra cứu</> : <><Search size={15} />Tìm trong sách</>}
          </button>
        </div>
        <div className="suggestions">
          <div className="suggestion-label">Bắt đầu với một câu hỏi gợi ý</div>
          <div className="suggestion-list">{starterQuestions.map((sample, index) => <button key={sample} type="button" className="suggestion-chip" onClick={() => setQuestion(sample)} data-testid={`button-suggestion-${index + 1}`}>{sample}</button>)}</div>
        </div>
      </form>
      <aside className="panel info-panel">
        <div className="info-head"><span className="info-icon"><ShieldCheck size={17} /></span><h3>Học có căn cứ</h3></div>
        <p className="info-text">Mỗi câu trả lời được neo vào đoạn văn cụ thể trong giáo trình. Mở nguồn để tự đọc và đối chiếu ngữ cảnh.</p>
        <div className="info-rule" />
        <div className="mode-line"><span className="mode-name">Nguồn trả lời</span><span className="tag">2 GIÁO TRÌNH</span></div>
        <div className="mode-line"><span className="mode-name">Chia đoạn</span><span className="tag">CỐ ĐỊNH / CẤU TRÚC</span></div>
        <div className="mode-line"><span className="mode-name">Truy xuất</span><span className="tag">NGỮ NGHĨA + TỪ KHÓA</span></div>
        <div className="info-rule" />
        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start', color: 'hsl(var(--muted-foreground))', fontSize: 10, lineHeight: 1.55 }}><CircleHelp size={14} style={{ flexShrink: 0, marginTop: 1 }} />Nếu tài liệu không có câu trả lời, trợ lý sẽ nói rõ thay vì suy đoán.</div>
      </aside>
    </div>
    {mutation.isPending && <section className="response-section" aria-live="polite"><div className="response-top"><h2 className="response-title">Đang đọc trong giáo trình</h2><span className="panel-kicker">TÌM ĐOẠN LIÊN QUAN…</span></div><LoadingPanel lines={5} /></section>}
    {mutation.isError && <section className="response-section"><ErrorState message={displayError} onRetry={retry} /></section>}
    {response && !mutation.isPending && <section className="response-section" aria-live="polite" data-testid="query-results">
      <div className="response-top"><h2 className="response-title">Kết quả tra cứu</h2><div className="metrics"><span className="metric-pill"><Clock3 size={12} />{response.queryTimeMs} ms</span><span className="metric-pill"><Layers3 size={12} />{response.contextWords} từ ngữ cảnh</span><span className="metric-pill">{response.model}</span></div></div>
      <article className="panel answer-card">
        <div className="answer-head"><div className="answer-label"><Sparkles size={14} />Tóm lược từ giáo trình</div><div className="grounded"><Check size={13} />{response.refused ? 'Đã nêu giới hạn nguồn' : 'Có căn cứ nguồn'}</div></div>
        <div className={response.refused ? 'answer-body refusal' : 'answer-body'} data-testid="text-answer">{response.answer}</div>
       {response.citations.length > 0 && <div className="citations"><p className="section-label">Đoạn được trích dẫn · {response.citations.length}</p><div className="citation-list">{response.citations.map((citation, index) => <div className="citation-chip" key={`${citation.chunkId}-${index}`} data-testid={`citation-${citation.chunkId}`}><span className="citation-number">{index + 1}</span><span>{citation.documentTitle} · {citation.section}</span><span className="citation-page">tr. {citation.page}</span></div>)}</div></div>}
      </article>
      <div className="section-block"><div className="section-head"><div><h2>Các đoạn đã truy xuất</h2><p>Đọc nguyên văn để kiểm tra cách câu trả lời được hình thành.</p></div><span className="tag">{response.retrievalMode.toUpperCase()} · {response.strategy.toUpperCase()}</span></div>
        {response.retrievedChunks.length ? <div className="chunk-list">{response.retrievedChunks.map((chunk, index) => <article className="panel chunk-card" key={chunk.chunkId} data-testid={`chunk-${chunk.chunkId}`}>
          <div className="chunk-header"><div><p className="chunk-title">Đoạn {index + 1} · {chunk.documentTitle}</p><div className="chunk-meta">{chunk.course} · {chunk.section || 'Chưa phân mục'} · Trang {chunk.page} · Mã đoạn {chunk.chunkId}</div></div><span className="score">ĐIỂM {chunk.score.toFixed(3)}</span></div>
          <p className="chunk-text">{chunk.text}</p><div className="rank-row">{chunk.semanticRank !== null && <span className="tag">Ngữ nghĩa #{chunk.semanticRank}</span>}{chunk.keywordRank !== null && <span className="tag">Từ khóa #{chunk.keywordRank}</span>}</div>
        </article>)}</div> : <div className="panel empty-state"><div className="empty-mark"><FileText size={19} /></div><h3 className="empty-title">Chưa có đoạn truy xuất</h3><p className="empty-copy">Truy vấn này không trả về đoạn văn nào trong nguồn học liệu.</p></div>}
      </div>
    </section>}
    {!response && !mutation.isPending && !mutation.isError && <div className="footer-note"><span>Hãy đặt câu hỏi cụ thể để tìm đúng đoạn trong sách.</span><span>Chỉ sử dụng nội dung từ kho học liệu được cung cấp.</span></div>}
  </div>;
}

function EvaluationPage() {
  const evaluation = useGetRagEvaluation();
  const formatMetric = (value: number) => `${(value * 100).toFixed(1)}%`;
  const maxScore = evaluation.data?.results.reduce((max, row) => Math.max(max, row.ndcgAt3, row.precisionAt3, row.recallAt3), 0) || 1;
  return <div className="page-wrap">
    <PageIntro eyebrow="Đo lường · đối chiếu · cải thiện" title="Chất lượng truy xuất." description="So sánh cách chia đoạn và chế độ tìm kiếm trên bộ câu hỏi đánh giá. Các chỉ số giúp nhìn rõ đoạn nào được tìm thấy — và mất bao lâu." />
    {evaluation.isLoading ? <div className="section-block"><LoadingPanel lines={6} /></div> : evaluation.isError ? <div className="section-block"><ErrorState message="Không tải được dữ liệu đánh giá." onRetry={() => { void evaluation.refetch(); }} /></div> : evaluation.data ? <>
      <section className="section-block" data-testid="evaluation-results">
        <div className="section-head"><div><h2>Chỉ số theo cấu hình</h2><p>Precision, recall và thứ hạng nghịch đảo ở top 3 kết quả.</p></div><span className="tag">{evaluation.data.results.length} CẤU HÌNH</span></div>
        {evaluation.data.results.length ? <div className="panel table-wrap"><table className="data-table metric-table"><thead><tr><th>Chia đoạn</th><th>Truy xuất</th><th>Precision@3</th><th>Recall@3</th><th>Hit@3</th><th>MRR</th><th>nDCG@3</th><th>Thời gian TB</th></tr></thead>
          <tbody>{evaluation.data.results.map((row, index) => <tr key={`${row.strategy}-${row.retrievalMode}-${index}`} data-testid={`row-evaluation-${index}`}><td><span className="strategy-badge">{row.strategy === 'recursive' ? 'Theo cấu trúc' : 'Cố định'}</span></td><td>{row.retrievalMode === 'hybrid' ? 'Kết hợp' : 'Ngữ nghĩa'}</td>
            {[row.precisionAt3, row.recallAt3, row.hitAt3, row.mrr, row.ndcgAt3].map((metric, metricIndex) => <td key={metricIndex} className={metricIndex === 4 ? 'bar-cell' : ''}>{metricIndex === 4 ? <div className="bar-line"><span className="bar-track"><span className="bar-fill" style={{ display: 'block', width: `${Math.max(0, Math.min(100, metric / maxScore * 100))}%` }} /></span><span className="bar-value">{formatMetric(metric)}</span></div> : formatMetric(metric)}</td>)}
            <td>{row.averageQueryTimeMs.toFixed(0)} ms</td></tr>)}</tbody></table></div> : <div className="panel empty-state"><div className="empty-mark"><ChartNoAxesCombined size={19} /></div><h3 className="empty-title">Chưa có kết quả đánh giá</h3><p className="empty-copy">Dữ liệu sẽ xuất hiện khi bộ đánh giá có kết quả.</p></div>}
      </section>
      <section className="section-block"><div className="section-head"><div><h2>Bộ câu hỏi chuẩn</h2><p>Các truy vấn dùng để kiểm tra khả năng tìm và kết nối kiến thức.</p></div><a className="tag download-link" href={`${import.meta.env.BASE_URL}evaluation_questions.csv`} download data-testid="link-download-evaluation">Tải CSV</a></div>
        {evaluation.data.questions.length ? <div className="question-list">{evaluation.data.questions.map((item) => <article className="panel eval-question" key={item.id} data-testid={`question-${item.id}`}>
          <div className="question-topline"><span className="question-id">{item.id}</span><span className="question-kind">{item.queryType === 'synthesis' ? 'Tổng hợp' : item.queryType === 'semantic' ? 'Ngữ nghĩa' : 'Từ khóa'}</span></div>
          <p className="question-text">{item.question}</p>
          <div className="ground-truth"><span>Căn cứ chuẩn:</span>{item.groundTruth.length ? item.groundTruth.map((citation, index) => <span className="tag" key={`${citation.source}-${citation.page}-${index}`}>{citation.documentTitle} · {citation.section} · tr. {citation.page}</span>) : <span>Chưa có trích dẫn chuẩn</span>}</div>
        </article>)}</div> : <div className="panel empty-state"><div className="empty-mark"><CircleHelp size={19} /></div><h3 className="empty-title">Bộ câu hỏi đang trống</h3><p className="empty-copy">Chưa có câu hỏi chuẩn để hiển thị.</p></div>}
      </section>
      {!!evaluation.data.notes.length && <section className="section-block panel" style={{ padding: 20 }}><div className="section-head"><div><h2>Ghi chú phương pháp</h2><p>Thông tin đi kèm bộ đánh giá.</p></div></div><ul className="note-list">{evaluation.data.notes.map((note, index) => <li key={`${index}-${note}`}><span className="note-mark">—</span>{note}</li>)}</ul></section>}
    </> : null}
    <div className="footer-note"><span>Đánh giá dựa trên trích dẫn chuẩn của từng câu hỏi.</span><span>METRICS / TOP 3</span></div>
  </div>;
}

function SourcesPage() {
  const stats = useGetRagStats();
  const data = stats.data;
  return <div className="page-wrap">
    <PageIntro eyebrow="Nguồn gốc · cấu trúc · độ phủ" title="Học liệu có xuất xứ." description="Hai giáo trình được lập chỉ mục để Study RAG tra cứu. Xem metadata và cách văn bản được chia thành các đoạn có thể truy xuất." />
    {stats.isLoading ? <section className="section-block"><LoadingPanel lines={5} /></section> : stats.isError ? <section className="section-block"><ErrorState message="Không tải được metadata học liệu." onRetry={() => { void stats.refetch(); }} /></section> : data ? <>
      <div className="stat-grid" data-testid="corpus-summary">
        <article className="stat-card"><div className="stat-label">Tài liệu</div><div className="stat-number" data-testid="text-document-count">{data.documents.length}</div><div className="stat-caption">giáo trình được cung cấp</div></article>
        <article className="stat-card"><div className="stat-label">Tổng số trang</div><div className="stat-number">{data.totalPages.toLocaleString('vi-VN')}</div><div className="stat-caption">trang học liệu đã lập chỉ mục</div></article>
        <article className="stat-card"><div className="stat-label">Trạng thái kho</div><div className="stat-number" style={{ fontSize: 25, textTransform: 'capitalize' }}>{data.status === 'ready' ? 'Sẵn sàng' : 'Đang tải'}</div><div className="stat-caption">embedding · {data.embeddingModel}</div></article>
      </div>
      <section className="section-block"><div className="section-head"><div><h2>Danh mục giáo trình</h2><p>Metadata trả về từ kho học liệu hiện tại.</p></div><span className="tag"><Database size={11} style={{ marginRight: 5 }} />{data.status.toUpperCase()}</span></div>
        {data.documents.length ? <div className="panel table-wrap"><table className="data-table"><thead><tr><th>Tài liệu</th><th>Môn học</th><th>Tác giả</th><th>Năm</th><th>Độ dài</th><th>Nguồn</th></tr></thead><tbody>{data.documents.map((document) => <tr key={document.documentId} data-testid={`row-document-${document.documentId}`}>
          <td><span className="doc-name">{document.title}</span><span className="doc-sub">Mã tài liệu · {document.documentId}</span></td><td>{document.course}</td><td>{document.author}</td><td>{document.year}</td><td>{document.pageCount} trang</td><td><span className="tag">{document.source}</span></td>
        </tr>)}</tbody></table></div> : <div className="panel empty-state"><div className="empty-mark"><BookOpen size={19} /></div><h3 className="empty-title">Chưa có tài liệu</h3><p className="empty-copy">Kho học liệu chưa trả về metadata giáo trình.</p></div>}
      </section>
      <section className="section-block"><div className="section-head"><div><h2>Cấu hình chia đoạn</h2><p>Cách nội dung được đóng gói trước khi tìm kiếm.</p></div></div>
        {data.strategies.length ? <div className="panel table-wrap"><table className="data-table"><thead><tr><th>Chiến lược</th><th>Số đoạn</th><th>Độ dài TB</th><th>Chồng lấp</th><th>Đơn vị</th></tr></thead><tbody>{data.strategies.map((item) => <tr key={item.strategy} data-testid={`row-strategy-${item.strategy}`}><td><span className="strategy-badge">{item.strategy === 'recursive' ? 'Theo cấu trúc' : 'Độ dài cố định'}</span></td><td>{item.chunkCount.toLocaleString('vi-VN')}</td><td>{item.averageWords.toLocaleString('vi-VN')}</td><td>{item.overlapWords.toLocaleString('vi-VN')}</td><td>từ / đoạn</td></tr>)}</tbody></table></div> : <div className="panel empty-state"><div className="empty-mark"><Layers3 size={19} /></div><h3 className="empty-title">Chưa có thống kê phân đoạn</h3><p className="empty-copy">Metadata hiện chưa bao gồm cấu hình chia đoạn.</p></div>}
      </section>
      <div className="section-block panel" style={{ display: 'flex', alignItems: 'flex-start', gap: 12, padding: 17 }}><span className="info-icon"><Gauge size={17} /></span><div><div style={{ fontSize: 12, fontWeight: 700 }}>Mô hình embedding</div><div style={{ marginTop: 4, fontSize: 11, color: 'hsl(var(--muted-foreground))' }}>{data.embeddingModel}</div></div><span className="tag" style={{ marginLeft: 'auto' }}><Check size={10} style={{ marginRight: 4 }} />{data.status}</span></div>
    </> : null}
    <div className="footer-note"><span>Nội dung trả lời được giới hạn trong các nguồn được liệt kê tại đây.</span><span>THƯ VIỆN HỌC LIỆU</span></div>
  </div>;
}

function Router() {
  const [location] = useLocation();
  return <ErrorBoundary resetKey={location}><AppShell><Switch>
    <Route path="/" component={AskPage} />
    <Route path="/evaluation" component={EvaluationPage} />
    <Route path="/sources" component={SourcesPage} />
    <Route component={NotFound} />
  </Switch></AppShell></ErrorBoundary>;
}

function App() {
  return <QueryClientProvider client={queryClient}>
    <TooltipProvider><WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}><Router /></WouterRouter><Toaster /></TooltipProvider>
  </QueryClientProvider>;
}

export default App;
