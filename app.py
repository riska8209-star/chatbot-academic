import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from chatbot_core import AcademicChatbot

APP_STYLESHEET = """
QMainWindow, QWidget#CentralRoot {
    background-color: #f1f5f9;
    font-family: "Noto Sans", "Segoe UI", "Inter", sans-serif;
}
QFrame#ChatCard {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
}
QFrame#HeaderBar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QLabel#TitleLabel {
    color: #0f172a;
    font-size: 16px;
    font-weight: 700;
}
QPushButton#ResetButton {
    background-color: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#ResetButton:hover {
    background-color: #e2e8f0;
}
QScrollArea#ChatScroll {
    border: none;
    background-color: #ffffff;
}
QWidget#MessagesContainer {
    background-color: #ffffff;
}
QScrollBar:vertical {
    border: none;
    background: transparent;
    width: 7px;
    margin: 6px 2px 6px 0px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QFrame#InputBar {
    background-color: #ffffff;
    border-top: 1px solid #e2e8f0;
    border-bottom-left-radius: 6px;
    border-bottom-right-radius: 6px;
}
QLineEdit#MessageInput {
    background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 14px;
}
QLineEdit#MessageInput:focus {
    background-color: #ffffff;
    border: 1px solid #2563eb;
}
QPushButton#SendButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 10px 20px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton#SendButton:hover {
    background-color: #1d4ed8;
}
QPushButton#SendButton:pressed {
    background-color: #1e40af;
}
QFrame#UserBubble {
    background-color: #2563eb;
    border-radius: 8px;
}
QLabel#UserText {
    color: #ffffff;
    font-size: 14px;
}
QFrame#BotBubble {
    background-color: #f1f5f9;
    border-radius: 8px;
}
QLabel#BotText {
    color: #0f172a;
    font-size: 14px;
}
QLabel#MetaCaption {
    color: #64748b;
    font-size: 11px;
    padding-left: 2px;
}
QLabel#SuggestionHeader {
    color: #475569;
    font-size: 12px;
    font-weight: 600;
    padding-top: 2px;
    padding-left: 2px;
}
QPushButton#SuggestionButton {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    text-align: left;
}
QPushButton#SuggestionButton:hover {
    background-color: #eff6ff;
    border: 1px solid #2563eb;
    color: #1d4ed8;
}
"""


class ChatbotApp(QMainWindow):
    """Aplikasi desktop ringan berbasis PyQt6 untuk Chatbot Akademik Kampus."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chatbot Akademik")
        self.resize(820, 660)
        self.setMinimumSize(540, 460)

        self.engine: AcademicChatbot | None = None
        self.load_error: str | None = None
        self._load_engine()

        self._build_ui()
        self.setStyleSheet(APP_STYLESHEET)
        self._show_welcome()

    def _load_engine(self) -> None:
        root = Path(__file__).resolve().parent
        try:
            self.engine = AcademicChatbot(
                model_path=root / "models" / "chatbot_model.joblib",
                metadata_path=root / "models" / "metadata.json",
            )
        except FileNotFoundError as exc:
            self.load_error = str(exc)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        outer = QHBoxLayout(central)
        outer.setContentsMargins(14, 14, 14, 14)

        card = QFrame()
        card.setObjectName("ChatCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        outer.addWidget(card)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # Header
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 14, 20, 14)

        title_lbl = QLabel("Chatbot Akademik")
        title_lbl.setObjectName("TitleLabel")
        header_layout.addWidget(title_lbl)
        header_layout.addStretch()

        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("ResetButton")
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(self._clear_chat)
        header_layout.addWidget(reset_btn)

        card_layout.addWidget(header)

        # Scrollable Chat Area
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("ChatScroll")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.messages_widget = QWidget()
        self.messages_widget.setObjectName("MessagesContainer")
        self.messages_layout = QVBoxLayout(self.messages_widget)
        self.messages_layout.setContentsMargins(20, 16, 20, 16)
        self.messages_layout.setSpacing(10)
        self.messages_layout.addStretch()

        self.scroll_area.setWidget(self.messages_widget)
        card_layout.addWidget(self.scroll_area, stretch=1)

        # Input Bar
        input_bar = QFrame()
        input_bar.setObjectName("InputBar")
        input_layout = QHBoxLayout(input_bar)
        input_layout.setContentsMargins(16, 12, 16, 14)
        input_layout.setSpacing(10)

        self.entry = QLineEdit()
        self.entry.setObjectName("MessageInput")
        self.entry.setPlaceholderText("Tulis pertanyaan akademik...")
        self.entry.returnPressed.connect(self._on_send)
        input_layout.addWidget(self.entry, stretch=1)

        send_btn = QPushButton("Kirim")
        send_btn.setObjectName("SendButton")
        send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        send_btn.clicked.connect(self._on_send)
        input_layout.addWidget(send_btn)

        card_layout.addWidget(input_bar)

    def _show_welcome(self) -> None:
        if self.load_error:
            self._add_bubble(
                "bot",
                "Model belum ditemukan.\n"
                "Silakan latih model di Google Colab (notebooks/train_chatbot_colab.ipynb) "
                "lalu letakkan `chatbot_model.joblib` ke folder `models/`, "
                "atau jalankan `python train.py` di terminal.",
            )
        else:
            self._add_bubble(
                "bot",
                "Halo! Silakan ajukan pertanyaan seputar informasi akademik kampus.",
            )

    def _clear_chat(self) -> None:
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._show_welcome()

    def _add_bubble(
        self,
        sender: str,
        text: str,
        caption: str = "",
        suggestions: list[str] | None = None,
    ) -> None:
        is_user = sender == "user"

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)

        col_widget = QWidget()
        col_layout = QVBoxLayout(col_widget)
        col_layout.setContentsMargins(0, 0, 0, 0)
        col_layout.setSpacing(4)

        bubble = QFrame()
        bubble.setObjectName("UserBubble" if is_user else "BotBubble")
        bubble.setMaximumWidth(780)

        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(14, 10, 14, 10)

        lbl = QLabel(text)
        lbl.setObjectName("UserText" if is_user else "BotText")
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        longest_line = max(text.splitlines(), key=len, default="")
        natural_w = QFontMetrics(lbl.font()).horizontalAdvance(longest_line)
        if natural_w > 0:
            lbl.setFixedWidth(min(natural_w + 16, 740))
        bubble_layout.addWidget(lbl)

        col_layout.addWidget(
            bubble,
            alignment=Qt.AlignmentFlag.AlignRight if is_user else Qt.AlignmentFlag.AlignLeft,
        )

        if caption:
            cap_lbl = QLabel(caption)
            cap_lbl.setObjectName("MetaCaption")
            col_layout.addWidget(cap_lbl, alignment=Qt.AlignmentFlag.AlignLeft)

        if suggestions:
            sug_header = QLabel("Mungkin maksud Anda:")
            sug_header.setObjectName("SuggestionHeader")
            col_layout.addWidget(sug_header, alignment=Qt.AlignmentFlag.AlignLeft)

            for q_text in suggestions:
                sug_btn = QPushButton(q_text)
                sug_btn.setObjectName("SuggestionButton")
                sug_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                sug_btn.setMaximumWidth(740)
                sug_btn.clicked.connect(lambda _checked=False, q=q_text: self._send_text(q))
                col_layout.addWidget(sug_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        if is_user:
            row_layout.addStretch()
            row_layout.addWidget(col_widget)
        else:
            row_layout.addWidget(col_widget)
            row_layout.addStretch()

        insert_pos = max(0, self.messages_layout.count() - 1)
        self.messages_layout.insertWidget(insert_pos, row_widget)
        QTimer.singleShot(20, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        scrollbar = self.scroll_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_send(self) -> None:
        text = self.entry.text().strip()
        if not text:
            return
        self.entry.clear()
        self._send_text(text)

    def _send_text(self, text: str) -> None:
        self._add_bubble("user", text)

        if self.engine is None:
            self._add_bubble("bot", self.load_error or "Model belum dimuat.")
            return

        res = self.engine.reply(text)
        caption = f"Intent: {res['intent']}  |  Akurasi Kemiripan: {res['similarity'] * 100:.1f}%"
        self._add_bubble(
            "bot",
            res["answer"],
            caption=caption,
            suggestions=res.get("suggestions") or None,
        )


def main() -> None:
    app = QApplication(sys.argv)
    window = ChatbotApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
