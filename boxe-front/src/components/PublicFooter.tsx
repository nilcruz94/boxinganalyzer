import "../styles/PublicFooter.css";

export default function PublicFooter() {
  return (
    <footer className="site-footer" aria-label="Rodapé">
      <div className="site-footer-inner">
        <div className="site-footer-signature">
          <span className="site-footer-dot" />
          <span className="site-footer-text">
            Desenvolvido por <strong>NCSoft</strong>
          </span>
        </div>

        <div className="site-footer-meta">© 2026 Boxing Analyzer</div>
      </div>
    </footer>
  );
}