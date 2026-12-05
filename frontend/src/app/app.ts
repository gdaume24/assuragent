/** Écran principal : état de la conversation et coordination des appels à l'API.
 * Le HTML présente les messages ; cette classe décide quoi envoyer et quoi afficher.
 */
import { Component, ElementRef, inject, signal, viewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { JsonPipe } from '@angular/common';
import { marked } from 'marked';
import { ApiService, Contract, Mode, Source, Step, Turn } from './api.service';

interface Message {
  /** Modèle d'affichage local ; il rassemble texte, sources et trace éventuelle. */
  role: 'user' | 'assistant';
  content: string;
  mode?: Mode;
  sources?: Source[];
  citations?: string[];
  steps?: Step[];
  error?: boolean;
}

@Component({
  selector: 'app-root',
  imports: [FormsModule, JsonPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  /** Service injecté par Angular : seul point de passage vers le backend. */
  private api = inject(ApiService);
  /** Référence à la zone défilante du fil de conversation. */
  private thread = viewChild<ElementRef<HTMLElement>>('thread');

  /** Signals : quand leur valeur change, Angular rafraîchit les éléments liés. */
  protected readonly messages = signal<Message[]>([]);
  protected readonly loading = signal(false);
  protected readonly mode = signal<Mode>('agent');
  protected readonly contract = signal<Contract>(null);
  protected question = '';

  protected readonly examples = [
    "On m'a cambriolé pendant mes vacances, 4 000 € de matériel volé. Combien vais-je toucher ?",
    "Mon lave-linge a inondé l'appartement du dessous hier. Que faire et avant quand ?",
    "Mon pare-brise est fissuré, je suis en tiers étendu. Ça me coûte combien ?",
    "J'ai laissé les clés sur ma voiture et on me l'a volée. Suis-je couvert ?",
  ];

  send(text = this.question): void {
    /** Valide le texte, conserve le contexte récent, puis choisit le mode API. */
    const question = text.trim();
    if (question.length < 3 || this.loading()) return;
    const history: Turn[] = this.messages()
      .filter((m) => !m.error)
      .slice(-6)
      .map(({ role, content }) => ({ role, content }));
    this.messages.update((m) => [...m, { role: 'user', content: question }]);
    this.question = '';
    this.loading.set(true);
    this.scroll();

    const done = (msg: Message) => {
      this.messages.update((m) => [...m, msg]);
      this.loading.set(false);
      this.scroll();
    };
    const fail = (err: { error?: { detail?: string } }) =>
      done({ role: 'assistant', content: err?.error?.detail ?? 'Le service est indisponible. Réessayez dans un instant.', error: true });

    if (this.mode() === 'agent') {
      this.api.agent(question, this.contract(), history).subscribe({
        next: (r) => done({ role: 'assistant', content: r.answer, mode: 'agent', steps: r.steps, citations: r.sources }),
        error: fail,
      });
    } else {
      this.api.ask(question, this.contract()).subscribe({
        next: (r) => done({ role: 'assistant', content: r.answer, mode: 'ask', sources: r.sources }),
        error: fail,
      });
    }
  }

  /** Rendu Markdown ; Angular assainit le HTML injecté via [innerHTML]. */
  protected md(text: string): string {
    return marked.parse(text ?? '', { async: false, breaks: true }) as string;
  }

  reset(): void {
    /** Efface le fil affiché pour démarrer une nouvelle conversation. */
    this.messages.set([]);
  }

  private scroll(): void {
    /** Attend le rendu Angular, puis amène le dernier message dans la vue. */
    setTimeout(() => this.thread()?.nativeElement.scrollTo({ top: 1e9, behavior: 'smooth' }));
  }
}
