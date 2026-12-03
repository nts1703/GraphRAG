import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'RAG LAB | Thí nghiệm RAG',
  description: 'Chạy thực tế Naive RAG, HyDE và Hybrid GraphRAG trên cùng một câu hỏi.',
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="vi"><body>{children}</body></html>;
}
